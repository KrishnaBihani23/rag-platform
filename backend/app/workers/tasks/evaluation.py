"""Evaluation as background work.

Both tasks here are long and chatty with a provider: generating forty questions
is forty model calls, and a run is one answer plus up to four judge calls per
item. Neither can be a request handler - a dataset generation that takes four
minutes would time out behind any proxy, and the browser would retry it.

They run on the "eval" queue for the same reason crawls do: one tuning run must
not sit in front of every tenant's file upload. Unlike crawls, there is no
dedicated worker service for it - the default worker serves both queues - because
evals are run deliberately by one person, not continuously by customers.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select, update

from app.core.config import get_settings
from app.core.tenancy import run_async_blocking, task_engine_session, tenant_session
from app.modules.evaluation.generate import DatasetGenerator, SourceChunk
from app.modules.evaluation.judge import get_judge
from app.modules.evaluation.models import EvalDataset, EvalItem, EvalRun
from app.modules.evaluation.runner import run_evaluation
from app.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)


def _embedder() -> Any:
    from app.modules.ingestion.embedding import get_embedder

    return get_embedder()


def _llm() -> Any:
    from app.modules.generation.llm import get_llm

    return get_llm()


# --- generating a dataset ---------------------------------------------------


async def _generate(
    tenant_id: UUID, dataset_id: UUID, n_answerable: int, n_unanswerable: int
) -> dict[str, Any]:
    from app.modules.ingestion.models import Chunk, Document, KnowledgeBase

    log = logger.bind(tenant_id=str(tenant_id), dataset_id=str(dataset_id))

    async with task_engine_session() as factory:
        async with tenant_session(tenant_id, session_factory=factory) as session:
            dataset = await session.scalar(select(EvalDataset).where(EvalDataset.id == dataset_id))
            if dataset is None:
                raise RuntimeError("the dataset disappeared before generation started")
            knowledge_base = await session.scalar(
                select(KnowledgeBase).where(KnowledgeBase.id == dataset.kb_id)
            )
            index_version = knowledge_base.active_index_version if knowledge_base else 1

            rows = (
                await session.execute(
                    select(
                        Chunk.id,
                        Chunk.document_id,
                        Chunk.text,
                        Chunk.token_count,
                        Chunk.heading_path,
                    )
                    .join(Document, Document.id == Chunk.document_id)
                    .where(
                        Chunk.kb_id == dataset.kb_id,
                        Chunk.index_version == index_version,
                        Document.deleted_at.is_(None),
                        # A question generated from a disabled document is a
                        # question the bot is supposed to refuse, scored as one it
                        # should answer. Day 14 produced exactly that: two items
                        # took their reference answer from the superseded 2025 fee
                        # circular, so the bot was marked WRONG for quoting the
                        # current figure.
                        Document.enabled.is_(True),
                    )
                    .order_by(Chunk.document_id, Chunk.ordinal)
                )
            ).all()

            # The topics the generator is told about, so its "unanswerable"
            # suggestions avoid things the knowledge base in fact covers.
            topics = [
                path
                for (path,) in (
                    await session.execute(
                        select(Chunk.heading_path)
                        .where(
                            Chunk.kb_id == dataset.kb_id,
                            Chunk.index_version == index_version,
                            Chunk.heading_path.isnot(None),
                        )
                        .distinct()
                        .limit(60)
                    )
                ).all()
                if path
            ]

        chunks = [
            SourceChunk(
                chunk_id=row[0],
                document_id=row[1],
                text=row[2],
                token_count=row[3] or 0,
                heading_path=row[4],
            )
            for row in rows
        ]
        log.info("eval_generate_started", chunks=len(chunks), topics=len(topics))

        generator = DatasetGenerator(_llm())
        report = await generator.generate(
            chunks,
            n_answerable=n_answerable,
            n_unanswerable=n_unanswerable,
            topics=topics,
        )

        async with tenant_session(tenant_id, session_factory=factory) as session:
            for item in report.items:
                session.add(
                    EvalItem(
                        tenant_id=tenant_id,
                        dataset_id=dataset_id,
                        question=item.question,
                        reference_answer=item.reference_answer or None,
                        kind=item.kind,
                        language=item.language,
                        ref_document_id=item.ref_document_id,
                        ref_quote=item.ref_quote,
                        approved=item.approved,
                        origin=item.origin,
                    )
                )

    log.info("eval_generate_finished", **report.as_dict())
    return report.as_dict()


@celery_app.task(name="eval.generate_dataset")  # type: ignore[misc]
def generate_dataset(
    tenant_id: str, dataset_id: str, n_answerable: int = 40, n_unanswerable: int = 10
) -> dict[str, Any]:
    # A lambda, not a coroutine: run_async_blocking takes a FACTORY, because a
    # coroutine created on one thread and awaited on another is a trap.
    return run_async_blocking(
        lambda: _generate(UUID(tenant_id), UUID(dataset_id), n_answerable, n_unanswerable)
    )


# --- running an evaluation ---------------------------------------------------


async def _run(tenant_id: UUID, run_id: UUID, approved_only: bool) -> dict[str, Any]:
    from app.modules.retrieval.rerank import get_reranker

    async with task_engine_session() as factory:
        embedder = _embedder()
        try:
            return await run_evaluation(
                factory,
                tenant_id=tenant_id,
                run_id=run_id,
                embedder=embedder,
                reranker=get_reranker(),
                llm=_llm(),
                judge=get_judge(embedder) if get_settings().eval_judge_model else None,
                approved_only=approved_only,
            )
        except Exception as exc:
            # A failed run is recorded as failed rather than left "running"
            # forever - a run stuck in a transient state is indistinguishable
            # from one still going, and nobody will trust the next one.
            logger.exception("eval_run_failed", run_id=str(run_id))
            async with tenant_session(tenant_id, session_factory=factory) as session:
                await session.execute(
                    update(EvalRun)
                    .where(EvalRun.id == run_id)
                    .values(
                        status="failed",
                        finished_at=datetime.now(UTC),
                        metrics={"error": type(exc).__name__},
                    )
                )
            raise


@celery_app.task(name="eval.run")  # type: ignore[misc]
def run_eval(tenant_id: str, run_id: str, approved_only: bool = True) -> dict[str, Any]:
    return run_async_blocking(lambda: _run(UUID(tenant_id), UUID(run_id), approved_only))
