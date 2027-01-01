"""Ingestion tasks: process one uploaded document, and remove deleted files.

Each stage runs in its own transaction on a single event loop. That split is
deliberate: "the job is running" and "the job failed" must be committed even
though the work between them did not succeed, so they cannot share a transaction
with it.

Retry policy mirrors the pipeline's own distinction. TransientEmbeddingError (a
429, a timeout, a 5xx) is retried with backoff up to three times. PipelineError is
permanent by construction - a corrupt file is still corrupt a minute later - so it
marks the document failed and returns. An UNEXPECTED exception is treated as
permanent too, because a bug that we do not understand is not made better by
running it three more times, and the alternative is a document stuck in "pending"
forever with no explanation.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

import structlog
from celery import Task

from app.core.config import get_settings
from app.core.observability.chat import build_job_trace, finalise
from app.core.tenancy import run_async_blocking, task_engine_session, tenant_session
from app.modules.ingestion.embedding import TransientEmbeddingError
from app.modules.ingestion.pipeline import (
    JobStats,
    PipelineError,
    embed_chunks,
    extract_and_chunk,
    index_chunks,
    load_document_context,
    mark_failure,
    mark_job_running,
    mark_success,
    resolve_embedder,
)
from app.modules.ingestion.storage import document_prefix, get_file_storage
from app.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)

MAX_RETRIES = 3
# 30s, 60s, 120s: an embedding rate-limit window is typically a minute.
RETRY_BACKOFF_SECONDS = 30


async def _process(tenant_id: UUID, document_id: UUID, job_id: UUID) -> dict[str, Any]:
    log = logger.bind(tenant_id=str(tenant_id), document_id=str(document_id), job_id=str(job_id))
    stats = JobStats()
    trace = build_job_trace(
        kind="file",
        tenant_id=tenant_id,
        job_id=job_id,
        document_id=document_id,
    )

    async with task_engine_session() as factory:
        # --- transaction 1: claim the job ------------------------------------
        async with tenant_session(tenant_id, session_factory=factory) as session:
            context = await load_document_context(session, document_id)
            await mark_job_running(session, job_id)
        log.info("ingestion_started", kind=context.kind, filename=context.filename)

        try:
            # --- no transaction: CPU-bound work on bytes ---------------------
            storage = get_file_storage()
            embedder = resolve_embedder()
            extracted, chunks, config = await asyncio.to_thread(
                extract_and_chunk, context, storage, stats
            )
            # Two stages from one threaded call: both are timed inside it, and
            # taking those measurements is more honest than wrapping the pair and
            # reporting one merged number.
            trace.record_stage(
                "extract",
                stats.timings.extract_ms,
                pages=stats.pages,
                blocks=stats.blocks,
                characters=stats.characters,
                kind=context.kind,
            )
            trace.record_stage(
                "chunk",
                stats.timings.chunk_ms,
                chunks=stats.chunks,
                target_tokens=config.target_tokens,
                contextual_header=config.contextual_header,
            )
            log.info(
                "ingestion_extracted",
                pages=stats.pages,
                blocks=stats.blocks,
                characters=stats.characters,
                chunks=stats.chunks,
                extract_ms=stats.timings.extract_ms,
                chunk_ms=stats.timings.chunk_ms,
            )

            title = extracted.title or context.title
            vectors = await asyncio.to_thread(embed_chunks, chunks, title, config, embedder, stats)
            trace.record_stage(
                "embed",
                stats.timings.embed_ms,
                chunks=len(vectors),
                embedded_tokens=stats.embedded_tokens,
                model=embedder.model_name,
            )
            log.info(
                "ingestion_embedded",
                chunks=len(vectors),
                embedded_tokens=stats.embedded_tokens,
                embed_ms=stats.timings.embed_ms,
                model=embedder.model_name,
            )

            # --- transaction 2: swap the chunks in, atomically ---------------
            with trace.observe("index") as step:
                async with tenant_session(tenant_id, session_factory=factory) as session:
                    await index_chunks(
                        session,
                        tenant_id=tenant_id,
                        context=context,
                        chunks=chunks,
                        vectors=vectors,
                        embedder=embedder,
                        source_type="file",
                        stats=stats,
                    )
                    await mark_success(session, job_id=job_id, document_id=document_id, stats=stats)
                step.set(indexed_chunks=stats.chunks, index_version=context.index_version)

        except PipelineError as exc:
            # --- transaction 3: record a permanent failure -------------------
            async with tenant_session(tenant_id, session_factory=factory) as session:
                await mark_failure(
                    session,
                    job_id=job_id,
                    document_id=document_id,
                    code=exc.code,
                    message=exc.message,
                    stats=stats,
                )
            log.warning("ingestion_failed", error_code=exc.code)
            # Recorded on the stage that broke: with the stages already in the
            # trace, "extraction failed" and "indexing failed" are one glance
            # apart instead of both being a red job.
            failed = trace.observations[-1] if trace.observations else trace.start("extract")
            failed.fail(exc.code, exc.message)
            trace.metadata.update(stats.as_dict())
            finalise(trace)
            return {"status": "failed", "error_code": exc.code, **stats.as_dict()}

    log.info("ingestion_succeeded", **stats.timings.as_dict())
    trace.metadata.update(stats.as_dict())
    finalise(trace)

    # The corpus changed, so the relevance thresholds measured against the old one
    # are out of date. Debounced to once an hour per knowledge base inside the
    # task - uploading forty files must not run forty calibrations.
    if get_settings().calibration_auto_enabled:
        from app.workers.tasks.calibration import recalibrate

        recalibrate.delay(str(tenant_id), str(context.kb_id))

    return {"status": "indexed", **stats.as_dict()}


@celery_app.task(  # type: ignore[misc]
    name="ingestion.process_document",
    bind=True,
    max_retries=MAX_RETRIES,
)
def process_document(self: Task, tenant_id: str, document_id: str, job_id: str) -> dict[str, Any]:
    """Extracts, chunks, embeds and indexes one uploaded document."""
    tenant = UUID(tenant_id)
    document = UUID(document_id)
    job = UUID(job_id)

    try:
        return run_async_blocking(lambda: _process(tenant, document, job))
    except TransientEmbeddingError as exc:
        attempt = self.request.retries + 1
        logger.warning(
            "ingestion_retry",
            tenant_id=tenant_id,
            document_id=document_id,
            job_id=job_id,
            attempt=attempt,
            max_retries=MAX_RETRIES,
            error=str(exc),
        )
        if attempt > MAX_RETRIES:
            # Out of retries: a transient error that persists IS permanent as far
            # as the user is concerned, so say so rather than leaving the document
            # pending for ever.
            run_async_blocking(
                lambda: _fail(
                    tenant,
                    document,
                    job,
                    "embedding_unavailable",
                    "Our text-processing service is temporarily unavailable. "
                    "Please try again in a few minutes.",
                )
            )
            return {"status": "failed", "error_code": "embedding_unavailable"}
        raise self.retry(
            exc=exc, countdown=RETRY_BACKOFF_SECONDS * (2**self.request.retries)
        ) from exc
    except Exception:  # noqa: BLE001 - see the module docstring
        logger.exception(
            "ingestion_unexpected_error",
            tenant_id=tenant_id,
            document_id=document_id,
            job_id=job_id,
        )
        run_async_blocking(
            lambda: _fail(
                tenant,
                document,
                job,
                "internal_error",
                "Something went wrong while processing this file. Please try "
                "uploading it again, or contact support if it keeps happening.",
            )
        )
        # The generic message above is what the user sees; the detail is in the
        # logged traceback above and never in the response.
        return {"status": "failed", "error_code": "internal_error"}


async def _fail(tenant_id: UUID, document_id: UUID, job_id: UUID, code: str, message: str) -> None:
    async with (
        task_engine_session() as factory,
        tenant_session(tenant_id, session_factory=factory) as session,
    ):
        await mark_failure(
            session,
            job_id=job_id,
            document_id=document_id,
            code=code,
            message=message,
            stats=JobStats(),
        )


@celery_app.task(name="ingestion.remove_document_file")  # type: ignore[misc]
def remove_document_file(tenant_id: str, document_id: str) -> dict[str, int]:
    """Deletes a deleted document's stored file.

    Runs after the DELETE endpoint has already removed the chunks and marked the
    document deleted, so the data is invisible the moment the request returns and
    this is only reclaiming disk. Safe to run twice: a missing prefix is not an
    error.
    """
    removed = get_file_storage().delete_prefix(document_prefix(UUID(tenant_id), UUID(document_id)))
    logger.info(
        "document_file_removed",
        tenant_id=tenant_id,
        document_id=document_id,
        files_removed=removed,
    )
    return {"files_removed": removed}
