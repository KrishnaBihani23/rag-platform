"""The retrieval tuning tool.

Returns all four ranked lists - dense, keyword, fused, reranked - with every
score and timing, and never calls the chat model. When an answer is wrong the
first question is always "did retrieval find the right chunk?", and this is the
only way to answer it without guessing: if the right chunk is not in the fused
list, the prompt is irrelevant.

Owner/admin only. It exposes chunk text and scores, which is the knowledge base's
contents sliced a way a viewer has no need for.
"""

from __future__ import annotations

import time
from typing import Annotated, Literal
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select, update

from app.core.tenancy import tenant_session
from app.modules.auth.deps import Principal, require_role
from app.modules.ingestion.embedding import get_embedder
from app.modules.ingestion.models import Chunk as ChunkRow
from app.modules.ingestion.models import Document, KnowledgeBase
from app.modules.retrieval.cache import get_cached_query_embedding, store_query_embedding
from app.modules.retrieval.calibration import apply_strictness
from app.modules.retrieval.gate import GATE_DENSE, evaluate_gate, gate_floor, gate_threshold
from app.modules.retrieval.hybrid import LOW_QUALITY_FLAG, Candidate, hybrid_search
from app.modules.retrieval.rerank import get_reranker

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["retrieval"])

DEBUG_ROLES = ("owner", "admin")
DebugPrincipal = Annotated[Principal, Depends(require_role(*DEBUG_ROLES))]

PREVIEW_CHARS = 300


class SearchDebugRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


class ScoredChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID
    title: str | None
    url: str | None
    filename: str | None
    heading_path: str | None
    page_start: int | None
    token_count: int | None
    preview: str
    dense_rank: int | None
    keyword_rank: int | None
    dense_score: float | None
    keyword_score: float | None
    rrf_score: float | None
    rerank_score: float | None


class SearchDebugResponse(BaseModel):
    query: str
    dense: list[ScoredChunk]
    keyword: list[ScoredChunk]
    fused: list[ScoredChunk]
    reranked: list[ScoredChunk]
    embed_ms: int
    dense_ms: int
    keyword_ms: int
    fuse_ms: int
    rerank_ms: int
    total_ms: int
    embed_cache_hit: bool
    reranker_model: str
    rerank_min_score: float
    best_rerank_score: float | None
    would_answer: bool
    # Which score the relevance gate actually used for this query, and what it
    # read: under RERANKER=noop that is dense similarity, not the rerank score,
    # and a debug view that showed only the rerank score would mislead.
    gate_metric: str
    gate_value: float | None
    gate_threshold: float
    keyword_rescue: bool
    # refused / soft / pass. "The model was never called" and "the model was
    # called and refused by itself" look identical from outside and need
    # completely different fixes.
    gate_zone: str
    gate_floor: float | None


def _to_scored(candidate: Candidate) -> ScoredChunk:
    preview = candidate.text[:PREVIEW_CHARS]
    if len(candidate.text) > PREVIEW_CHARS:
        preview += "..."
    return ScoredChunk(
        chunk_id=candidate.chunk_id,
        document_id=candidate.document_id,
        title=candidate.title,
        url=candidate.url,
        filename=candidate.filename,
        heading_path=candidate.heading_path,
        page_start=candidate.page_start,
        token_count=candidate.token_count,
        preview=preview,
        dense_rank=candidate.dense_rank,
        keyword_rank=candidate.keyword_rank,
        dense_score=candidate.dense_score,
        keyword_score=candidate.keyword_score,
        rrf_score=candidate.rrf_score,
        rerank_score=candidate.rerank_score,
    )


@router.post("/knowledge-bases/{kb_id}/search-debug")
async def search_debug(
    kb_id: UUID, payload: SearchDebugRequest, principal: DebugPrincipal
) -> SearchDebugResponse:
    """Runs retrieval and reranking, and stops there."""
    assert principal.tenant_id is not None
    tenant_id = principal.tenant_id
    started = time.monotonic()

    import asyncio

    from app.core.config import get_settings

    settings = get_settings()
    embedder = get_embedder()
    reranker = get_reranker()

    async with tenant_session(tenant_id, principal.user_id) as session:
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        )
        if knowledge_base is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found."
            )
        index_version = knowledge_base.active_index_version

    embed_started = time.monotonic()
    cached = await get_cached_query_embedding(tenant_id, embedder.model_name, payload.query)
    cache_hit = cached is not None
    if cached is None:
        vector = await asyncio.to_thread(embedder.embed_query, payload.query)
        await store_query_embedding(tenant_id, embedder.model_name, payload.query, vector)
    else:
        vector = cached
    embed_ms = int((time.monotonic() - embed_started) * 1000)

    async with tenant_session(tenant_id, principal.user_id) as session:
        retrieval = await hybrid_search(
            session,
            tenant_id=tenant_id,
            kb_id=kb_id,
            index_version=index_version,
            query=payload.query,
            query_vector=vector,
        )

    import copy

    outcome = await asyncio.to_thread(
        reranker.rerank_timed, payload.query, copy.deepcopy(retrieval.fused)
    )

    best = outcome.best_score
    gate = evaluate_gate(
        score_scale=reranker.score_scale,
        reranked=outcome.candidates,
        best_rerank_score=best,
        retrieval=retrieval,
        settings=settings,
    )
    return SearchDebugResponse(
        query=payload.query,
        dense=[_to_scored(c) for c in retrieval.dense],
        keyword=[_to_scored(c) for c in retrieval.keyword],
        fused=[_to_scored(c) for c in retrieval.fused],
        reranked=[_to_scored(c) for c in outcome.candidates[: settings.rag_context_k]],
        embed_ms=embed_ms,
        dense_ms=retrieval.dense_ms,
        keyword_ms=retrieval.keyword_ms,
        fuse_ms=retrieval.fuse_ms,
        rerank_ms=outcome.rerank_ms,
        total_ms=int((time.monotonic() - started) * 1000),
        embed_cache_hit=cache_hit,
        reranker_model=outcome.model,
        rerank_min_score=settings.rerank_min_score,
        best_rerank_score=best,
        # The same decision the pipeline would make, so the tuning tool shows
        # whether a question would be answered at all before anyone asks it.
        would_answer=gate.answerable,
        gate_metric=gate.metric,
        gate_value=gate.value,
        gate_threshold=gate.threshold,
        keyword_rescue=gate.keyword_rescue,
        gate_zone=gate.zone,
        gate_floor=gate.floor,
    )


class ChunkText(BaseModel):
    """One chunk in full, for the "Show full text" control on a citation card."""

    chunk_id: UUID
    document_id: UUID
    title: str | None
    url: str | None
    filename: str | None
    heading_path: str | None
    page_start: int | None
    text: str
    token_count: int | None
    flags: list[str]
    # True when the chunk is excluded from retrieval because extraction produced
    # text that does not read as language. The viewer labels it rather than
    # hiding it: an owner needs to SEE that a file came out badly.
    low_quality: bool


@router.get("/chunks/{chunk_id}")
async def get_chunk_text(chunk_id: UUID, principal: DebugPrincipal) -> ChunkText:
    """The full text of one chunk.

    Tenant-scoped by construction: the query runs inside `tenant_session`, so row
    level security makes another tenant's chunk invisible rather than forbidden,
    and the handler returns 404 for it without a branch of its own. That is the
    same shape as every other by-id lookup here, and it is deliberate - a 403
    would confirm the id exists.
    """
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        row = (
            await session.execute(
                select(
                    ChunkRow.id,
                    ChunkRow.document_id,
                    ChunkRow.heading_path,
                    ChunkRow.text,
                    ChunkRow.token_count,
                    ChunkRow.flags,
                    # Labelled: the column is named "metadata" in the database,
                    # and `row.metadata` collides with SQLAlchemy's own attribute.
                    ChunkRow.metadata_.label("chunk_metadata"),
                    Document.title,
                    Document.canonical_url,
                    Document.url,
                    Document.filename,
                )
                .join(Document, Document.id == ChunkRow.document_id)
                .where(ChunkRow.id == chunk_id, Document.deleted_at.is_(None))
            )
        ).first()

    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found.")

    metadata = dict(row.chunk_metadata or {})
    page_start = metadata.get("page_start")
    flags = list(row.flags or [])
    return ChunkText(
        chunk_id=row.id,
        document_id=row.document_id,
        title=row.title,
        url=row.canonical_url or row.url,
        filename=row.filename,
        heading_path=row.heading_path,
        page_start=page_start if isinstance(page_start, int) else None,
        text=row.text,
        token_count=row.token_count,
        flags=flags,
        low_quality=LOW_QUALITY_FLAG in flags,
    )


class StrictnessRequest(BaseModel):
    """Answer strictness: auto, or a manual override."""

    strictness: Literal["auto", "strict", "balanced", "lenient"]


class StrictnessResponse(BaseModel):
    strictness: str
    gate_threshold: float
    hard_floor: float
    calibration: dict[str, object] | None


def _strictness_response(pipeline_config: dict[str, object]) -> StrictnessResponse:
    calibration = pipeline_config.get("gate_calibration")
    return StrictnessResponse(
        strictness=str(pipeline_config.get("gate_strictness") or "auto"),
        gate_threshold=gate_threshold(GATE_DENSE, pipeline_config=pipeline_config),
        hard_floor=gate_floor(pipeline_config=pipeline_config),
        calibration=calibration if isinstance(calibration, dict) else None,
    )


@router.get("/knowledge-bases/{kb_id}/strictness")
async def read_strictness(kb_id: UUID, principal: DebugPrincipal) -> StrictnessResponse:
    """The thresholds in force, and the calibration that chose them."""
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        )
        if knowledge_base is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found."
            )
        return _strictness_response(dict(knowledge_base.pipeline_config or {}))


@router.put("/knowledge-bases/{kb_id}/strictness")
async def set_strictness(
    kb_id: UUID, payload: StrictnessRequest, principal: DebugPrincipal
) -> StrictnessResponse:
    """Overrides the calibrated threshold, or returns to the calibrated value.

    A SHIFT from the calibrated number rather than an absolute one, so "Strict"
    means the same thing - stricter than this corpus needs - on a corpus
    calibrated at 0.34 and one calibrated at 0.44.
    """
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        )
        if knowledge_base is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found."
            )
        updated = apply_strictness(dict(knowledge_base.pipeline_config or {}), payload.strictness)
        await session.execute(
            update(KnowledgeBase).where(KnowledgeBase.id == kb_id).values(pipeline_config=updated)
        )
        return _strictness_response(updated)


@router.post("/knowledge-bases/{kb_id}/recalibrate", status_code=status.HTTP_202_ACCEPTED)
async def recalibrate_knowledge_base(kb_id: UUID, principal: DebugPrincipal) -> dict[str, str]:
    """Queues a fresh calibration of this knowledge base's thresholds.

    Queued rather than run inline: it generates about fifteen questions with the
    model and runs a retrieval for each, which is a minute of work and real money.
    """
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        )
        if knowledge_base is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found."
            )

    from app.workers.tasks.calibration import recalibrate

    # force=True: the owner pressed the button, so the one-per-hour debounce that
    # protects against nine sources finishing at once does not apply.
    recalibrate.delay(str(principal.tenant_id), str(kb_id), True)
    logger.info("calibration_queued", kb_id=str(kb_id), tenant_id=str(principal.tenant_id))
    return {"status": "queued"}
