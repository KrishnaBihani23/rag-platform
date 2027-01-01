"""The ingestion pipeline: a stored file becomes indexed chunks.

Stage order is load -> extract -> normalise -> chunk -> embed -> index, and each
stage is timed so a slow document can be diagnosed from its job stats alone
without re-running anything.

Two properties matter more than speed:

IDEMPOTENCE. Running the pipeline twice on the same document must leave exactly
one set of chunks, not two. The indexing step therefore DELETEs this document's
chunks for this index_version and inserts the new ones in ONE transaction - so a
reader either sees the old set or the new set, never both and never neither.

HONEST FAILURE. A failure is either permanent (a corrupt file, a scanned PDF, an
unsupported encoding - re-running changes nothing) or transient (the embedding
provider is rate-limiting us). The two are distinguished by exception type, not by
inspecting messages, and only transient ones are retried. A permanent failure
stores a message written for an institute owner, because that is what the
dashboard shows them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.ingestion.chunking import Chunk, ChunkingConfig, chunk_blocks, chunk_flags
from app.modules.ingestion.embedding import (
    Embedder,
    EmbeddingError,
    TransientEmbeddingError,
    embedding_cost_inr,
    get_embedder,
)
from app.modules.ingestion.extractors import extract
from app.modules.ingestion.models import Chunk as ChunkRow
from app.modules.ingestion.models import Document, IngestionJob, KnowledgeBase
from app.modules.ingestion.storage import FileStorage, get_file_storage
from app.modules.ingestion.types import ExtractedDocument, ExtractionError

logger = structlog.get_logger(__name__)


class PipelineError(Exception):
    """A permanent pipeline failure, with a code and a user-facing message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class StageTimings:
    """Milliseconds per stage, filled in as the pipeline runs."""

    extract_ms: int = 0
    chunk_ms: int = 0
    embed_ms: int = 0
    index_ms: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "extract_ms": self.extract_ms,
            "chunk_ms": self.chunk_ms,
            "embed_ms": self.embed_ms,
            "index_ms": self.index_ms,
        }


@dataclass
class JobStats:
    """What the job row records about a run. Surfaced in the dashboard."""

    pages: int | None = None
    characters: int = 0
    blocks: int = 0
    chunks: int = 0
    embedded_tokens: int = 0
    embedding_model: str | None = None
    timings: StageTimings = field(default_factory=StageTimings)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "pages": self.pages,
            "characters": self.characters,
            "blocks": self.blocks,
            "chunks": self.chunks,
            "embedded_tokens": self.embedded_tokens,
            "embedding_model": self.embedding_model,
            # So a job row says what it cost, not just what it did.
            "embedding_cost_inr": embedding_cost_inr(self.embedded_tokens),
            **self.timings.as_dict(),
            **self.extra,
        }


class _Timer:
    """Wall-clock milliseconds for one stage."""

    def __init__(self) -> None:
        self._start = time.monotonic()

    def ms(self) -> int:
        return int((time.monotonic() - self._start) * 1000)


@dataclass(frozen=True)
class DocumentContext:
    """Everything the pipeline needs about the document it is processing."""

    document_id: UUID
    kb_id: UUID
    storage_key: str
    kind: str
    filename: str | None
    title: str | None
    index_version: int
    pipeline_config: dict[str, Any]


async def load_document_context(session: AsyncSession, document_id: UUID) -> DocumentContext:
    """Reads the document and its knowledge base's pipeline config.

    Runs under the tenant's RLS context, so a document id from another tenant is
    simply not found - the worker cannot be tricked into processing one by being
    handed its id.
    """
    document = await session.scalar(select(Document).where(Document.id == document_id))
    if document is None:
        raise PipelineError("document_missing", "This document no longer exists.")
    if document.deleted_at is not None:
        raise PipelineError("document_deleted", "This document has been deleted.")

    knowledge_base = await session.scalar(
        select(KnowledgeBase).where(KnowledgeBase.id == document.kb_id)
    )
    if knowledge_base is None:
        raise PipelineError("knowledge_base_missing", "This knowledge base no longer exists.")

    metadata = dict(document.metadata_ or {})
    storage_key = metadata.get("storage_key")
    kind = metadata.get("kind")
    if not isinstance(storage_key, str) or not isinstance(kind, str):
        raise PipelineError(
            "file_missing",
            "We lost track of the uploaded file. Please upload it again.",
        )

    return DocumentContext(
        document_id=document.id,
        kb_id=document.kb_id,
        storage_key=storage_key,
        kind=kind,
        filename=document.filename,
        title=document.title,
        index_version=knowledge_base.active_index_version,
        pipeline_config=dict(knowledge_base.pipeline_config or {}),
    )


def extract_and_chunk(
    context: DocumentContext,
    storage: FileStorage,
    stats: JobStats,
) -> tuple[ExtractedDocument, list[Chunk], ChunkingConfig]:
    """Stages 1-4: load the file, extract blocks, normalise, chunk.

    Synchronous and free of database access on purpose - it is CPU-bound work on
    bytes, and holding a transaction open across it would pin a connection for the
    whole of a large PDF's parse.
    """
    timer = _Timer()
    try:
        with storage.open(context.storage_key) as handle:
            document = extract(handle, context.kind, filename=context.filename)
    except FileNotFoundError as exc:
        raise PipelineError(
            "file_missing", "We could not find the uploaded file. Please upload it again."
        ) from exc
    except ExtractionError as exc:
        # Already carries a code and a message written for the user.
        raise PipelineError(exc.code, exc.message) from exc
    stats.timings.extract_ms = timer.ms()

    stats.pages = (
        int(document.metadata["page_count"]) if "page_count" in document.metadata else None  # type: ignore[call-overload]
    )
    stats.characters = document.character_count
    stats.blocks = len(document.blocks)
    if document.metadata.get("truncated"):
        stats.extra["truncated"] = True
        stats.extra["truncated_at"] = document.metadata.get("truncated_at")
    if document.metadata.get("encoding"):
        stats.extra["encoding"] = document.metadata["encoding"]

    if not document.blocks:
        raise PipelineError(
            "no_text_found",
            "We could not find any text in this file. Please check it opens correctly "
            "and try again.",
        )

    timer = _Timer()
    config = ChunkingConfig.from_pipeline_config(context.pipeline_config)
    chunks = chunk_blocks(document.blocks, config)
    stats.timings.chunk_ms = timer.ms()
    stats.chunks = len(chunks)

    if not chunks:
        raise PipelineError(
            "no_text_found", "This file produced no indexable text. Please try another file."
        )

    return document, chunks, config


def embed_chunks(
    chunks: list[Chunk],
    document_title: str | None,
    config: ChunkingConfig,
    embedder: Embedder,
    stats: JobStats,
) -> list[list[float]]:
    """Stage 5. Transient provider failures propagate for the caller to retry."""
    timer = _Timer()
    texts = [
        chunk.embedding_text(
            document_title=document_title, contextual_header=config.contextual_header
        )
        for chunk in chunks
    ]
    vectors = embedder.embed_documents(texts)
    stats.timings.embed_ms = timer.ms()
    stats.embedded_tokens = sum(chunk.token_count for chunk in chunks)
    stats.embedding_model = embedder.model_name
    return vectors


async def index_chunks(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    context: DocumentContext,
    chunks: list[Chunk],
    vectors: list[list[float]],
    embedder: Embedder,
    source_type: str,
    stats: JobStats,
) -> None:
    """Stage 6: replace this document's chunks, in one transaction.

    DELETE-then-INSERT rather than an upsert: chunk COUNT changes between runs
    (edit a document and it re-chunks differently), so there is no stable key to
    upsert on. Scoped to this index_version so a future re-embedding at a new
    version can be built alongside the live one rather than replacing it.
    """
    timer = _Timer()

    await session.execute(
        delete(ChunkRow).where(
            ChunkRow.document_id == context.document_id,
            ChunkRow.index_version == context.index_version,
        )
    )

    session.add_all(
        [
            ChunkRow(
                tenant_id=tenant_id,
                kb_id=context.kb_id,
                document_id=context.document_id,
                ordinal=chunk.ordinal,
                heading_path=chunk.heading_path,
                text=chunk.text,
                token_count=chunk.token_count,
                embedding=vector,
                metadata_={
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "block_types": chunk.block_types,
                    "source_type": source_type,
                    "filename": context.filename,
                    "embedding_model": embedder.model_name,
                },
                flags=chunk_flags(chunk.text),
                index_version=context.index_version,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
    )
    await session.flush()
    stats.timings.index_ms = timer.ms()


async def mark_job_running(session: AsyncSession, job_id: UUID) -> None:
    await session.execute(
        update(IngestionJob)
        .where(IngestionJob.id == job_id)
        .values(status="running", started_at=datetime.now(UTC))
    )


async def mark_success(
    session: AsyncSession, *, job_id: UUID, document_id: UUID, stats: JobStats
) -> None:
    now = datetime.now(UTC)
    await session.execute(
        update(IngestionJob)
        .where(IngestionJob.id == job_id)
        .values(status="succeeded", finished_at=now, stats=stats.as_dict(), error=None)
    )
    await session.execute(
        update(Document).where(Document.id == document_id).values(status="indexed")
    )


async def mark_failure(
    session: AsyncSession,
    *,
    job_id: UUID,
    document_id: UUID,
    code: str,
    message: str,
    stats: JobStats,
) -> None:
    """Records a permanent failure on both the job and the document.

    The message is stored on the DOCUMENT's metadata as well as the job, because
    the documents list shows a failure reason without joining to jobs.
    """
    now = datetime.now(UTC)
    await session.execute(
        update(IngestionJob)
        .where(IngestionJob.id == job_id)
        .values(status="failed", finished_at=now, error=f"{code}: {message}", stats=stats.as_dict())
    )

    document = await session.scalar(select(Document).where(Document.id == document_id))
    if document is not None:
        metadata = dict(document.metadata_ or {})
        metadata["error_code"] = code
        metadata["error_message"] = message
        await session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(status="failed", metadata_=metadata)
        )


def resolve_embedder() -> Embedder:
    """The embedder for this run.

    A configuration problem (no key, wrong dimension) surfaces as a permanent
    pipeline failure rather than an unhandled exception, so the document is marked
    failed with an explanation instead of the task retrying forever.
    """
    try:
        return get_embedder()
    except EmbeddingError as exc:
        raise PipelineError(exc.code, exc.message) from exc


__all__ = [
    "DocumentContext",
    "JobStats",
    "PipelineError",
    "StageTimings",
    "TransientEmbeddingError",
    "embed_chunks",
    "extract_and_chunk",
    "get_file_storage",
    "index_chunks",
    "load_document_context",
    "mark_failure",
    "mark_job_running",
    "mark_success",
    "resolve_embedder",
]
