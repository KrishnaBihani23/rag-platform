"""The evaluation API. Owner/admin only.

Owner/admin rather than any member for two reasons: a dataset generation and a run
both spend money on the tenant's plan, and the results expose chunk text and
retrieval scores - the knowledge base sliced a way a viewer has no need for.

Every lookup goes through tenant_session, so another tenant's dataset, item or
run id is a 404 rather than a 403: whether that id exists is itself information.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.tenancy import tenant_session
from app.modules.auth.deps import Principal, require_role
from app.modules.evaluation.compare import ResultRow, compare_runs
from app.modules.evaluation.models import EvalDataset, EvalItem, EvalResult, EvalRun
from app.modules.evaluation.portability import export_dataset, import_dataset
from app.modules.ingestion.models import KnowledgeBase

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["evaluation"])

EVAL_ROLES = ("owner", "admin")
EvalPrincipal = Annotated[Principal, Depends(require_role(*EVAL_ROLES))]

# Generation is one model call per item; a request for a thousand questions is a
# mistake, not an intention.
MAX_ANSWERABLE = 200
MAX_UNANSWERABLE = 100


# --- payloads ---------------------------------------------------------------


class GenerateRequest(BaseModel):
    n_answerable: int = Field(default=40, ge=1, le=MAX_ANSWERABLE)
    n_unanswerable: int = Field(default=10, ge=0, le=MAX_UNANSWERABLE)
    name: str | None = None


class DatasetResponse(BaseModel):
    id: UUID
    kb_id: UUID
    name: str
    origin: str
    created_at: datetime
    item_count: int = 0
    approved_count: int = 0


class ItemResponse(BaseModel):
    id: UUID
    dataset_id: UUID
    question: str
    reference_answer: str | None
    kind: str
    language: str
    ref_document_id: UUID | None
    ref_quote: str | None
    approved: bool
    origin: str
    created_at: datetime


class ItemPatch(BaseModel):
    """Every field optional: this serves both "approve" and "fix the wording"."""

    question: str | None = None
    reference_answer: str | None = None
    kind: str | None = Field(default=None, pattern="^(answerable|unanswerable)$")
    language: str | None = Field(default=None, pattern="^(en|hinglish|hi)$")
    ref_quote: str | None = None
    approved: bool | None = None


class ItemCreate(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    reference_answer: str | None = None
    kind: str = Field(default="answerable", pattern="^(answerable|unanswerable)$")
    language: str = Field(default="en", pattern="^(en|hinglish|hi)$")
    ref_document_id: UUID | None = None
    ref_quote: str | None = None
    # A human wrote it, so it is approved unless they say otherwise.
    approved: bool = True


class RunRequest(BaseModel):
    dataset_id: UUID
    label: str = Field(min_length=1, max_length=120)
    # Field names from Settings, e.g. {"rerank_depth": 15}. Applied through a
    # ContextVar for the run only - see app.core.config.settings_override.
    config_overrides: dict[str, Any] | None = None
    approved_only: bool = True


class RunResponse(BaseModel):
    id: UUID
    dataset_id: UUID
    label: str
    status: str
    config: dict[str, Any]
    git_sha: str | None
    metrics: dict[str, Any]
    cost_inr: float
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    results: list[dict[str, Any]] = []


# --- helpers ------------------------------------------------------------------


async def _require_kb(db: AsyncSession, kb_id: UUID) -> KnowledgeBase:
    knowledge_base = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if knowledge_base is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Knowledge base not found.")
    return knowledge_base


async def _require_dataset(db: AsyncSession, dataset_id: UUID) -> EvalDataset:
    dataset = await db.scalar(select(EvalDataset).where(EvalDataset.id == dataset_id))
    if dataset is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.")
    return dataset


async def _require_run(db: AsyncSession, run_id: UUID) -> EvalRun:
    run = await db.scalar(select(EvalRun).where(EvalRun.id == run_id))
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evaluation run not found.")
    return run


def _validate_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Rejects unknown setting names up front.

    A typo here would otherwise produce a run labelled "rerank depth 15" that
    quietly used 30, and that number could end up in a committed baseline.
    """
    if not overrides:
        return {}
    unknown = sorted(set(overrides) - set(Settings.model_fields))
    if unknown:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"Unknown configuration settings: {', '.join(unknown)}",
        )
    return dict(overrides)


def _git_sha() -> str | None:
    """The commit a run was made at, when the image carries it."""
    import os

    return os.environ.get("GIT_SHA") or None


# --- datasets -------------------------------------------------------------------


@router.post(
    "/knowledge-bases/{kb_id}/eval/datasets/generate",
    status_code=status.HTTP_202_ACCEPTED,
)
async def generate_dataset(
    kb_id: UUID,
    payload: GenerateRequest,
    principal: EvalPrincipal,
) -> dict[str, Any]:
    """Queues generation of a golden dataset. Returns the dataset immediately.

    202, not 201: the dataset row exists but its items do not yet, and generation
    is one model call per item.
    """
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        await _require_kb(session, kb_id)
        dataset = EvalDataset(
            tenant_id=principal.tenant_id,
            kb_id=kb_id,
            name=payload.name or f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            origin="mixed",
        )
        session.add(dataset)
        await session.flush()
        dataset_id = dataset.id

    from app.workers.tasks.evaluation import generate_dataset as task

    task.delay(
        str(principal.tenant_id),
        str(dataset_id),
        payload.n_answerable,
        payload.n_unanswerable,
    )
    logger.info(
        "eval_dataset_generation_queued",
        tenant_id=str(principal.tenant_id),
        dataset_id=str(dataset_id),
        n_answerable=payload.n_answerable,
        n_unanswerable=payload.n_unanswerable,
    )
    return {"id": str(dataset_id), "status": "queued"}


@router.get("/knowledge-bases/{kb_id}/eval/datasets")
async def list_datasets(kb_id: UUID, principal: EvalPrincipal) -> list[DatasetResponse]:
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        await _require_kb(session, kb_id)
        datasets = (
            (
                await session.execute(
                    select(EvalDataset)
                    .where(EvalDataset.kb_id == kb_id)
                    .order_by(EvalDataset.created_at.desc())
                )
            )
            .scalars()
            .all()
        )

        responses = []
        for dataset in datasets:
            total, approved = (
                await session.execute(
                    select(
                        func.count(EvalItem.id),
                        func.count(EvalItem.id).filter(EvalItem.approved.is_(True)),
                    ).where(EvalItem.dataset_id == dataset.id)
                )
            ).one()
            responses.append(
                DatasetResponse(
                    id=dataset.id,
                    kb_id=dataset.kb_id,
                    name=dataset.name,
                    origin=dataset.origin,
                    created_at=dataset.created_at,
                    item_count=int(total or 0),
                    approved_count=int(approved or 0),
                )
            )
        return responses


# --- items -------------------------------------------------------------------


@router.get("/eval/datasets/{dataset_id}/items")
async def list_items(
    dataset_id: UUID,
    principal: EvalPrincipal,
    kind: Annotated[str | None, Query(pattern="^(answerable|unanswerable)$")] = None,
) -> list[ItemResponse]:
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        await _require_dataset(session, dataset_id)
        query = select(EvalItem).where(EvalItem.dataset_id == dataset_id)
        if kind:
            query = query.where(EvalItem.kind == kind)
        items = (
            (await session.execute(query.order_by(EvalItem.kind, EvalItem.created_at)))
            .scalars()
            .all()
        )
        return [ItemResponse.model_validate(item, from_attributes=True) for item in items]


@router.post("/eval/datasets/{dataset_id}/items", status_code=status.HTTP_201_CREATED)
async def create_item(
    dataset_id: UUID, payload: ItemCreate, principal: EvalPrincipal
) -> ItemResponse:
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        await _require_dataset(session, dataset_id)
        item = EvalItem(
            tenant_id=principal.tenant_id,
            dataset_id=dataset_id,
            question=payload.question,
            reference_answer=payload.reference_answer,
            kind=payload.kind,
            language=payload.language,
            ref_document_id=payload.ref_document_id,
            ref_quote=payload.ref_quote,
            approved=payload.approved,
            origin="manual",
        )
        session.add(item)
        await session.flush()
        return ItemResponse.model_validate(item, from_attributes=True)


@router.patch("/eval/items/{item_id}")
async def update_item(item_id: UUID, payload: ItemPatch, principal: EvalPrincipal) -> ItemResponse:
    """Edits or approves one item. This is the human review step."""
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        item = await session.scalar(select(EvalItem).where(EvalItem.id == item_id))
        if item is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Item not found.")

        changes = payload.model_dump(exclude_unset=True)
        for field_name, value in changes.items():
            setattr(item, field_name, value)
        await session.flush()
        logger.info(
            "eval_item_updated",
            tenant_id=str(principal.tenant_id),
            item_id=str(item_id),
            fields=sorted(changes),
        )
        return ItemResponse.model_validate(item, from_attributes=True)


# --- runs -------------------------------------------------------------------


@router.post("/eval/runs", status_code=status.HTTP_202_ACCEPTED)
async def create_run(payload: RunRequest, principal: EvalPrincipal) -> dict[str, Any]:
    assert principal.tenant_id is not None
    overrides = _validate_overrides(payload.config_overrides)

    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        await _require_dataset(session, payload.dataset_id)
        run = EvalRun(
            tenant_id=principal.tenant_id,
            dataset_id=payload.dataset_id,
            label=payload.label,
            config={"overrides": overrides},
            git_sha=_git_sha(),
            status="queued",
        )
        session.add(run)
        await session.flush()
        run_id = run.id

    from app.workers.tasks.evaluation import run_eval

    run_eval.delay(str(principal.tenant_id), str(run_id), payload.approved_only)
    logger.info(
        "eval_run_queued",
        tenant_id=str(principal.tenant_id),
        run_id=str(run_id),
        label=payload.label,
        overrides=sorted(overrides),
    )
    return {"id": str(run_id), "status": "queued"}


@router.get("/eval/runs")
async def list_runs(
    principal: EvalPrincipal,
    dataset_id: Annotated[UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> list[RunResponse]:
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        query = select(EvalRun)
        if dataset_id:
            query = query.where(EvalRun.dataset_id == dataset_id)
        runs = (
            (await session.execute(query.order_by(EvalRun.created_at.desc()).limit(limit)))
            .scalars()
            .all()
        )
        return [_run_response(run, []) for run in runs]


@router.get("/eval/runs/compare")
async def compare(
    principal: EvalPrincipal,
    a: Annotated[UUID, Query()],
    b: Annotated[UUID, Query()],
) -> dict[str, Any]:
    """Metric deltas plus the items whose verdict flipped between two runs.

    Declared BEFORE /eval/runs/{run_id}: otherwise "compare" is matched as a run
    id and every request 422s on the uuid parse.
    """
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        run_a = await _require_run(session, a)
        run_b = await _require_run(session, b)
        rows_a = await _result_rows(session, a)
        rows_b = await _result_rows(session, b)

    comparison = compare_runs(rows_a, rows_b, run_a.metrics, run_b.metrics)
    return {
        "a": {"id": str(run_a.id), "label": run_a.label, "status": run_a.status},
        "b": {"id": str(run_b.id), "label": run_b.label, "status": run_b.status},
        **comparison.as_dict(),
    }


@router.get("/eval/runs/{run_id}")
async def get_run(run_id: UUID, principal: EvalPrincipal) -> RunResponse:
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        run = await _require_run(session, run_id)
        results = (
            await session.execute(
                select(EvalResult, EvalItem)
                .join(EvalItem, EvalItem.id == EvalResult.item_id)
                .where(EvalResult.run_id == run_id)
                .order_by(EvalItem.kind, EvalItem.created_at)
            )
        ).all()

    return _run_response(
        run,
        [
            {
                "item_id": str(result.item_id),
                "question": item.question,
                "kind": item.kind,
                "language": item.language,
                "reference_answer": item.reference_answer,
                "answer": result.answer,
                "answer_status": result.answer_status,
                "hit_rank_fused": result.hit_rank_fused,
                "hit_rank_reranked": result.hit_rank_reranked,
                "metrics": result.metrics,
                "first_token_ms": result.first_token_ms,
                "total_ms": result.total_ms,
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "cost_inr": float(result.cost_inr),
                "retrieved": result.retrieved,
            }
            for result, item in results
        ],
    )


async def _result_rows(session: AsyncSession, run_id: UUID) -> list[ResultRow]:
    rows = (
        await session.execute(
            select(EvalResult, EvalItem)
            .join(EvalItem, EvalItem.id == EvalResult.item_id)
            .where(EvalResult.run_id == run_id)
        )
    ).all()
    return [
        ResultRow(
            item_id=result.item_id,
            question=item.question,
            answer=result.answer or "",
            answer_status=result.answer_status,
            metrics=result.metrics,
        )
        for result, item in rows
    ]


def _run_response(run: EvalRun, results: list[dict[str, Any]]) -> RunResponse:
    return RunResponse(
        id=run.id,
        dataset_id=run.dataset_id,
        label=run.label,
        status=run.status,
        config=run.config,
        git_sha=run.git_sha,
        metrics=run.metrics,
        cost_inr=float(run.cost_inr),
        started_at=run.started_at,
        finished_at=run.finished_at,
        created_at=run.created_at,
        results=results,
    )


class DatasetImportRequest(BaseModel):
    """An exported dataset file, optionally merged into an existing dataset."""

    payload: dict[str, Any]
    dataset_id: UUID | None = None
    name: str | None = Field(default=None, max_length=200)


@router.get("/eval/datasets/{dataset_id}/export")
async def export_eval_dataset(dataset_id: UUID, principal: EvalPrincipal) -> dict[str, Any]:
    """The dataset as JSON, so `reset-db` stops destroying approved work."""
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        await _require_dataset(session, dataset_id)
        return await export_dataset(session, dataset_id)


@router.post("/knowledge-bases/{kb_id}/eval/datasets/import")
async def import_eval_dataset(
    kb_id: UUID, payload: DatasetImportRequest, principal: EvalPrincipal
) -> dict[str, Any]:
    """Restores an exported dataset, matching items by question text.

    Idempotent on purpose: the realistic sequence is export, reset, reload the
    demo corpus, import - and then import again when something went wrong in the
    middle of it.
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
        try:
            report = await import_dataset(
                session,
                tenant_id=principal.tenant_id,
                payload=payload.payload,
                kb_id=kb_id,
                dataset_id=payload.dataset_id,
                name=payload.name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return report.as_dict()
