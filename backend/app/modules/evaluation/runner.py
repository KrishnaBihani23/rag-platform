"""Running an evaluation: ask every approved question, score every answer.

Runs through the REAL pipeline - the same answer_question() that serves the
playground - with persist=False. That matters more than it sounds. An evaluation
harness that reimplements retrieval and generation measures the harness, and the
first time the two drift the eval starts certifying a system nobody is running.
The only difference is that nothing is written to conversations or messages,
because a customer's history is not a scratchpad for forty test questions.

Concurrency is 3. The limit is the provider, not us: the answer model and the
judge are the same proxy, each item costs one answer plus up to four judge calls,
and an unbounded fan-out over fifty items earns a wall of 429s that looks like a
quality regression.

Config overrides are applied with settings_override, which is a ContextVar - so a
run at rerank depth 15 does not reconfigure the live traffic sharing the process.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select, update

from app.core.config import get_settings, settings_override
from app.core.observability.chat import finalise
from app.core.observability.trace import RequestTrace
from app.core.tenancy import SessionFactory, tenant_session
from app.modules.evaluation.judge import JudgeSample, LLMJudge
from app.modules.evaluation.metrics import (
    Aggregate,
    citation_count,
    is_refusal,
    numeric_fact_check,
    percentile,
    score_ranking,
)
from app.modules.evaluation.models import EvalDataset, EvalItem, EvalResult, EvalRun
from app.modules.generation.citations import FALLBACK_ANSWER
from app.modules.generation.llm import LLM
from app.modules.generation.pipeline import (
    BotContext,
    PipelineCapture,
    answer_question,
)
from app.modules.generation.snapshot import RuntimeFacts, config_snapshot
from app.modules.ingestion.chunking import count_tokens
from app.modules.ingestion.embedding import Embedder, embedding_cost_inr
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import Reranker

logger = structlog.get_logger(__name__)

# How many ranked candidates are stored per item. 30 is the fused list's width,
# so this keeps the whole thing rather than a prefix of it.
STORED_CANDIDATES = 30


@dataclass
class ItemOutcome:
    """One scored question."""

    item_id: UUID
    answer: str = ""
    answer_status: str | None = None
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    hit_rank_fused: int | None = None
    hit_rank_reranked: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    first_token_ms: int | None = None
    total_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_inr: Decimal = Decimal("0")


def _candidate_rows(fused: list[Candidate], reranked: list[Candidate]) -> list[dict[str, Any]]:
    """The two rankings merged into one storable record per chunk."""
    reranked_positions = {c.chunk_id: index for index, c in enumerate(reranked, start=1)}
    rows = []
    for position, candidate in enumerate(fused[:STORED_CANDIDATES], start=1):
        rows.append(
            {
                "chunk_id": str(candidate.chunk_id),
                "document_id": str(candidate.document_id) if candidate.document_id else None,
                "heading_path": candidate.heading_path,
                "fused_rank": position,
                "rrf_score": candidate.rrf_score,
                "dense_rank": candidate.dense_rank,
                "keyword_rank": candidate.keyword_rank,
                "reranked_rank": reranked_positions.get(candidate.chunk_id),
                "rerank_score": candidate.rerank_score,
            }
        )
    return rows


async def evaluate_item(
    session_factory: SessionFactory,
    *,
    tenant_id: UUID,
    bot: BotContext,
    item: EvalItem,
    run_id: UUID,
    embedder: Embedder,
    reranker: Reranker,
    llm: LLM,
    judge: LLMJudge | None,
    fallback: str,
) -> ItemOutcome:
    """Asks one question and scores the answer. Never raises."""
    outcome = ItemOutcome(item_id=item.id)
    capture = PipelineCapture()

    trace = RequestTrace(
        name="chat",
        session_id=str(run_id),
        tags=[
            f"tenant:{tenant_id}",
            f"bot:{bot.bot_id}",
            "channel:eval",
            f"env:{get_settings().env}",
            # The tag that makes a run's traces findable as a group.
            f"eval:{run_id}",
        ],
        metadata=config_snapshot(RuntimeFacts(index_version=bot.index_version)),
        sampled_in=True,
    )

    try:
        async for _ in answer_question(
            session_factory,
            tenant_id=tenant_id,
            user_id=None,
            bot=bot,
            user_message=item.question,
            channel="eval",
            embedder=embedder,
            reranker=reranker,
            llm=llm,
            trace=trace,
            # The whole reason an eval can be run against a live tenant.
            persist=False,
            capture=capture,
        ):
            pass
    except Exception as exc:  # noqa: BLE001 - one bad item must not end the run
        logger.warning("eval_item_failed", item_id=str(item.id), error=type(exc).__name__)
        outcome.answer_status = "error"
        outcome.metrics = {"error": type(exc).__name__}
        return outcome

    outcome.answer = capture.answer
    outcome.answer_status = capture.answer_status
    outcome.tokens_in = capture.tokens_in
    outcome.tokens_out = capture.tokens_out
    if capture.timings is not None:
        outcome.first_token_ms = capture.timings.first_token_ms
        outcome.total_ms = capture.timings.total_ms

    fused = capture.retrieval.fused if capture.retrieval else []
    outcome.retrieved = _candidate_rows(fused, capture.reranked)

    metrics: dict[str, Any] = {
        "kind": item.kind,
        "language": item.language,
        "citations": citation_count(capture.answer),
        "embed_cache_hit": capture.embed_cache_hit,
    }

    refused = is_refusal(capture.answer_status, capture.answer, fallback)

    if item.kind == "unanswerable":
        # The only thing that matters: did it decline? A wrong answer to a
        # question with no answer is the failure this half of the dataset exists
        # to catch.
        metrics["correct_refusal"] = 1.0 if refused else 0.0
    else:
        metrics["answered"] = 0.0 if refused else 1.0
        # Retrieval, scored twice - on the fused list and on the reranked one.
        # The pair is the evidence for whether the reranker earns its second.
        if item.ref_quote:
            fused_metrics = score_ranking(item.ref_quote, [c.text for c in fused])
            reranked_metrics = score_ranking(item.ref_quote, [c.text for c in capture.reranked])
            metrics["fused"] = fused_metrics.as_dict()
            metrics["reranked"] = reranked_metrics.as_dict()
            outcome.hit_rank_fused = fused_metrics.hit_rank
            outcome.hit_rank_reranked = reranked_metrics.hit_rank

        if item.reference_answer:
            check = numeric_fact_check(item.reference_answer, capture.answer)
            if check.applicable:
                metrics["numeric_fact_check"] = 1.0 if check.passed else 0.0
                metrics["numeric_missing"] = check.missing

    # The judged metrics, for answerable items that produced an answer. Judging a
    # correct refusal would score it 0 for relevancy and read as a failure.
    #
    # eval_judge_enabled is read HERE rather than where the judge is built, so a
    # run's own config override controls it - the override is a ContextVar and is
    # only in force inside the run.
    if (
        judge is not None
        and get_settings().eval_judge_enabled
        and item.kind == "answerable"
        and not refused
    ):
        scores = await judge.score(
            JudgeSample(
                question=item.question,
                answer=capture.answer,
                contexts=capture.context_texts,
                reference_answer=item.reference_answer,
            )
        )
        metrics.update(scores.as_dict())
        outcome.tokens_in += scores.tokens_in
        outcome.tokens_out += scores.tokens_out

    outcome.metrics = metrics

    from app.modules.generation.pipeline import _cost_inr

    # Chat tokens plus the query embedding. A cached embedding costs nothing, and
    # `capture.embed_cache_hit` says which - so a second run over the same dataset
    # is honestly cheaper rather than merely looking cheaper.
    embed_tokens = 0 if capture.embed_cache_hit else count_tokens(item.question)
    outcome.cost_inr = _cost_inr(outcome.tokens_in, outcome.tokens_out) + Decimal(
        str(embedding_cost_inr(embed_tokens))
    )
    metrics["embedding_tokens"] = embed_tokens

    # Traced under the run's tag, after the answer is scored.
    trace.metadata["eval_item_id"] = str(item.id)
    finalise(trace)
    return outcome


def aggregate(outcomes: list[ItemOutcome]) -> dict[str, Any]:
    """Run-level metrics: overall, per kind, per language, latency and cost.

    Means are taken only over the items where a metric applies. A judged metric
    the judge skipped is absent, not zero - averaging a failed judge call in as a
    zero would read as a quality regression, which is the one thing an evaluation
    framework must never invent.
    """
    buckets: dict[str, Aggregate] = {}

    def add(key: str, value: float | None) -> None:
        if value is None:
            return
        buckets.setdefault(key, Aggregate()).add(value)

    for outcome in outcomes:
        metrics = outcome.metrics
        kind = str(metrics.get("kind") or "unknown")
        language = str(metrics.get("language") or "unknown")

        for arm in ("fused", "reranked"):
            scores = metrics.get(arm)
            if isinstance(scores, dict):
                for name in ("hit@1", "hit@3", "hit@5", "mrr@10", "ndcg@5"):
                    value = scores.get(name)
                    if isinstance(value, int | float):
                        add(f"{arm}.{name}", float(value))
                        add(f"{arm}.{name}.lang.{language}", float(value))

        for name in (
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ):
            value = metrics.get(name)
            if isinstance(value, int | float):
                add(name, float(value))

        for name in ("answered", "correct_refusal", "numeric_fact_check"):
            value = metrics.get(name)
            if isinstance(value, int | float):
                add(name, float(value))

        citations = metrics.get("citations")
        if isinstance(citations, int) and kind == "answerable":
            add("citation_rate", 1.0 if citations > 0 else 0.0)

    summary: dict[str, Any] = {name: bucket.mean for name, bucket in sorted(buckets.items())}
    summary["counts"] = {
        "items": len(outcomes),
        "answerable": sum(1 for o in outcomes if o.metrics.get("kind") == "answerable"),
        "unanswerable": sum(1 for o in outcomes if o.metrics.get("kind") == "unanswerable"),
        "errors": sum(1 for o in outcomes if o.answer_status == "error"),
    }

    first_tokens = [float(o.first_token_ms) for o in outcomes if o.first_token_ms is not None]
    totals = [float(o.total_ms) for o in outcomes if o.total_ms is not None]
    summary["latency"] = {
        "first_token_ms_p50": percentile(first_tokens, 0.50),
        "first_token_ms_p95": percentile(first_tokens, 0.95),
        "total_ms_p50": percentile(totals, 0.50),
        "total_ms_p95": percentile(totals, 0.95),
    }
    summary["cost_inr"] = float(sum((o.cost_inr for o in outcomes), Decimal("0")))
    summary["tokens_in"] = sum(o.tokens_in for o in outcomes)
    summary["tokens_out"] = sum(o.tokens_out for o in outcomes)
    return summary


async def run_evaluation(
    session_factory: SessionFactory,
    *,
    tenant_id: UUID,
    run_id: UUID,
    embedder: Embedder,
    reranker: Reranker,
    llm: LLM,
    judge: LLMJudge | None,
    approved_only: bool = True,
) -> dict[str, Any]:
    """The whole run. Returns the aggregated metrics."""
    started = datetime.now(UTC)

    async with tenant_session(tenant_id, session_factory=session_factory) as session:
        run = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
        if run is None:
            raise ValueError(f"eval run {run_id} not found")
        dataset = await session.scalar(select(EvalDataset).where(EvalDataset.id == run.dataset_id))
        if dataset is None:
            raise ValueError("the run's dataset is gone")

        query = select(EvalItem).where(EvalItem.dataset_id == run.dataset_id)
        if approved_only:
            # Unreviewed items are excluded by default: a generated
            # "unanswerable" that is in fact answerable penalises the bot for
            # being right, and would move a baseline for the wrong reason.
            query = query.where(EvalItem.approved.is_(True))
        items = list((await session.execute(query.order_by(EvalItem.created_at))).scalars().all())

        overrides = dict(run.config.get("overrides") or {})
        kb_id = dataset.kb_id
        await session.execute(
            update(EvalRun).where(EvalRun.id == run_id).values(status="running", started_at=started)
        )

    bot = await _bot_for_kb(session_factory, tenant_id=tenant_id, kb_id=kb_id)
    fallback = bot.fallback_answer or FALLBACK_ANSWER

    log = logger.bind(run_id=str(run_id), tenant_id=str(tenant_id), items=len(items))
    log.info("eval_run_started", overrides=sorted(overrides))

    semaphore = asyncio.Semaphore(get_settings().eval_concurrency)

    async def one(item: EvalItem) -> ItemOutcome:
        async with semaphore:
            return await evaluate_item(
                session_factory,
                tenant_id=tenant_id,
                bot=bot,
                item=item,
                run_id=run_id,
                embedder=embedder,
                reranker=reranker,
                llm=llm,
                judge=judge,
                fallback=fallback,
            )

    # The override wraps the whole gather, so every item - and every thread
    # asyncio.to_thread spawns from it - sees the same configuration.
    with settings_override(**overrides) as effective:
        if "reranker" in overrides:
            # Re-resolved INSIDE the override. The caller built a reranker from
            # the ambient configuration, which is the wrong one for an arm whose
            # whole purpose is to change it - without this, the "no reranking"
            # experiment would quietly run with the cross-encoder and report that
            # reranking makes no difference.
            from app.modules.retrieval.rerank import get_reranker

            reranker = get_reranker()
            log.info("eval_reranker_overridden", reranker=reranker.model_name)

        outcomes = await asyncio.gather(*(one(item) for item in items))
        snapshot = config_snapshot(
            RuntimeFacts(index_version=bot.index_version, reranker_name=reranker.model_name),
            effective,
        )

    metrics = aggregate(list(outcomes))
    finished = datetime.now(UTC)

    async with tenant_session(tenant_id, session_factory=session_factory) as session:
        for outcome in outcomes:
            session.add(
                EvalResult(
                    tenant_id=tenant_id,
                    run_id=run_id,
                    item_id=outcome.item_id,
                    answer=outcome.answer,
                    answer_status=outcome.answer_status,
                    retrieved=outcome.retrieved,
                    hit_rank_fused=outcome.hit_rank_fused,
                    hit_rank_reranked=outcome.hit_rank_reranked,
                    metrics=outcome.metrics,
                    first_token_ms=outcome.first_token_ms,
                    total_ms=outcome.total_ms,
                    tokens_in=outcome.tokens_in,
                    tokens_out=outcome.tokens_out,
                    cost_inr=outcome.cost_inr,
                )
            )
        await session.execute(
            update(EvalRun)
            .where(EvalRun.id == run_id)
            .values(
                status="succeeded",
                metrics=metrics,
                # The configuration as it actually ran, overrides folded in, so
                # the numbers can always be attributed.
                config={"overrides": overrides, "effective": snapshot},
                cost_inr=Decimal(str(metrics.get("cost_inr", 0))),
                finished_at=finished,
            )
        )

    log.info(
        "eval_run_finished",
        duration_s=int((finished - started).total_seconds()),
        cost_inr=metrics.get("cost_inr"),
        hit5_reranked=metrics.get("reranked.hit@5"),
    )
    return metrics


async def _bot_for_kb(
    session_factory: SessionFactory, *, tenant_id: UUID, kb_id: UUID
) -> BotContext:
    """The bot that answers for this knowledge base."""
    from app.modules.ingestion.models import KnowledgeBase
    from app.modules.tenants.models import Bot, Tenant

    async with tenant_session(tenant_id, session_factory=session_factory) as session:
        bot = await session.scalar(select(Bot).where(Bot.kb_id == kb_id))
        if bot is None:
            raise ValueError(f"no bot is attached to knowledge base {kb_id}")
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        )
        tenant = await session.scalar(select(Tenant).where(Tenant.id == tenant_id))
        return BotContext(
            bot_id=bot.id,
            kb_id=kb_id,
            name=bot.name,
            institute_name=tenant.name if tenant else bot.name,
            index_version=knowledge_base.active_index_version if knowledge_base else 1,
            config=dict(bot.config or {}),
            pipeline_config=(dict(knowledge_base.pipeline_config or {}) if knowledge_base else {}),
        )
