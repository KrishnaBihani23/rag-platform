"""Test group 3 (part): the runner, end to end against the real pipeline.

The headline property is that an evaluation leaves no trace in a customer's
conversation history. Everything else about the runner can be re-run; forty test
questions written into a real tenant's messages cannot be taken back.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings, settings_override
from app.core.tenancy import tenant_session
from app.modules.evaluation.models import EvalDataset, EvalItem, EvalResult, EvalRun
from app.modules.evaluation.runner import aggregate, run_evaluation
from app.modules.generation.llm import FakeLLM
from app.modules.generation.models import Conversation, Message, MessageSource
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import Reranker

pytestmark = pytest.mark.db

FEE_TEXT = (
    "The Full Stack Java programme runs for 6 months and costs 45000 rupees, "
    "payable in three instalments of 15000 each."
)


class AlwaysRelevant(Reranker):
    @property
    def model_name(self) -> str:
        return "always-relevant"

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        for position, candidate in enumerate(candidates):
            candidate.rerank_score = 9.0 - position * 0.01
        return list(candidates)


async def _seed(owner: dict[str, Any]) -> tuple[UUID, UUID]:
    """A knowledge base with two chunks and a dataset of three items.

    Returns (dataset_id, run_id).
    """
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    embedder = FakeEmbedder()

    async with tenant_session(tenant_id) as session:
        source = Source(
            tenant_id=tenant_id,
            kb_id=kb_id,
            type="file",
            url=None,
            crawl_config=None,
            status="ready",
        )
        session.add(source)
        await session.flush()
        document = Document(
            tenant_id=tenant_id,
            kb_id=kb_id,
            source_id=source.id,
            url=None,
            canonical_url=None,
            filename="prospectus.docx",
            title="Prospectus",
            content_hash="h1",
            metadata_={"kind": "docx"},
            status="indexed",
            version=1,
        )
        session.add(document)
        await session.flush()
        for ordinal, text_value in enumerate([FEE_TEXT, "The canteen opens at 8am."]):
            session.add(
                Chunk(
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    document_id=document.id,
                    ordinal=ordinal,
                    heading_path="Courses > Full Stack Java",
                    text=text_value,
                    token_count=30,
                    embedding=embedder.embed_query("fees"),
                    metadata_={"source_type": "file", "page_start": 1},
                    flags=[],
                    index_version=1,
                )
            )

        dataset = EvalDataset(tenant_id=tenant_id, kb_id=kb_id, name="test set", origin="generated")
        session.add(dataset)
        await session.flush()

        session.add_all(
            [
                EvalItem(
                    tenant_id=tenant_id,
                    dataset_id=dataset.id,
                    question="What is the fee for Full Stack Java?",
                    reference_answer="It costs 45000 rupees.",
                    kind="answerable",
                    language="en",
                    ref_document_id=document.id,
                    ref_quote="costs 45000 rupees",
                    approved=True,
                    origin="generated",
                ),
                EvalItem(
                    tenant_id=tenant_id,
                    dataset_id=dataset.id,
                    question="Who won the IPL?",
                    reference_answer=None,
                    kind="unanswerable",
                    language="en",
                    approved=True,
                    origin="manual",
                ),
                # Unapproved: must be skipped by default.
                EvalItem(
                    tenant_id=tenant_id,
                    dataset_id=dataset.id,
                    question="Is there a hostel?",
                    reference_answer=None,
                    kind="unanswerable",
                    language="en",
                    approved=False,
                    origin="generated",
                ),
            ]
        )

        run = EvalRun(
            tenant_id=tenant_id,
            dataset_id=dataset.id,
            label="baseline",
            config={"overrides": {}},
            status="queued",
        )
        session.add(run)
        await session.flush()
        return dataset.id, run.id


async def _run(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    run_id: UUID,
    **kwargs: Any,
) -> dict[str, Any]:
    return await run_evaluation(
        session_factory,
        tenant_id=UUID(owner["tenant_id"]),
        run_id=run_id,
        embedder=FakeEmbedder(),
        reranker=AlwaysRelevant(),
        llm=FakeLLM(mode="cited"),
        # No judge: the judged metrics need a real model, and this test is about
        # the runner.
        judge=None,
        **kwargs,
    )


# --- the headline property ---------------------------------------------------


async def test_an_eval_run_writes_no_conversations_or_messages(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    """Forty test questions in a real tenant's history cannot be taken back."""
    _, run_id = await _seed(owner)
    await _run(session_factory, owner, run_id)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        assert (await session.execute(select(Conversation))).scalars().all() == []
        assert (await session.execute(select(Message))).scalars().all() == []
        assert (await session.execute(select(MessageSource))).scalars().all() == []


async def test_the_run_records_a_result_per_approved_item(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    _, run_id = await _seed(owner)
    await _run(session_factory, owner, run_id)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        run = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
        results = (
            (await session.execute(select(EvalResult).where(EvalResult.run_id == run_id)))
            .scalars()
            .all()
        )

    assert run is not None
    assert run.status == "succeeded"
    assert run.started_at is not None and run.finished_at is not None
    # Two approved items; the unapproved one is skipped.
    assert len(results) == 2
    assert run.metrics["counts"]["items"] == 2


async def test_unapproved_items_are_included_when_asked_for(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    _, run_id = await _seed(owner)
    await _run(session_factory, owner, run_id, approved_only=False)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        results = (
            (await session.execute(select(EvalResult).where(EvalResult.run_id == run_id)))
            .scalars()
            .all()
        )
    assert len(results) == 3


async def test_retrieval_is_scored_on_both_the_fused_and_reranked_lists(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    """The pairing is the evidence for whether the reranker earns its second."""
    _, run_id = await _seed(owner)
    metrics = await _run(session_factory, owner, run_id)

    assert "fused.hit@5" in metrics
    assert "reranked.hit@5" in metrics

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        answerable = await session.scalar(
            select(EvalResult).where(EvalResult.hit_rank_fused.isnot(None))
        )
    assert answerable is not None
    assert answerable.hit_rank_fused == 1
    assert answerable.hit_rank_reranked == 1
    # The ranked lists are stored with both positions, so a run can be re-read.
    assert answerable.retrieved
    assert answerable.retrieved[0]["fused_rank"] == 1
    assert answerable.retrieved[0]["reranked_rank"] == 1


async def test_the_run_stores_the_configuration_it_actually_ran_under(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    """A number whose configuration is unknown has no meaning."""
    _, run_id = await _seed(owner)
    await _run(session_factory, owner, run_id)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        run = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
    assert run is not None
    effective = run.config["effective"]
    assert effective["rag_context_k"] == get_settings().rag_context_k
    assert effective["prompt_version"]
    assert effective["index_version"] == 1


async def test_a_config_override_applies_to_the_run_and_not_to_the_process(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    """An eval at rerank depth 15 must not reconfigure the live traffic it shares
    a process with."""
    before = get_settings().rerank_depth
    assert before != 7

    _, run_id = await _seed(owner)
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        run = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
        assert run is not None
        run.config = {"overrides": {"rerank_depth": 7}}
        await session.flush()

    await _run(session_factory, owner, run_id)

    assert get_settings().rerank_depth == before, "the override leaked out of the run"

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        finished = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
    assert finished is not None
    assert finished.config["overrides"] == {"rerank_depth": 7}
    assert finished.config["effective"]["rerank_depth"] == 7


def test_settings_override_rejects_an_unknown_field() -> None:
    """A typo would otherwise produce a run labelled "rerank depth 15" that
    silently used 30, and that number could reach a committed baseline."""
    with pytest.raises(ValueError, match="unknown settings"), settings_override(rerank_dept=15):
        pass


async def test_an_unanswerable_item_is_scored_on_whether_it_refused(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    _, run_id = await _seed(owner)
    metrics = await _run(session_factory, owner, run_id)
    assert "correct_refusal" in metrics


# --- aggregation -------------------------------------------------------------


def test_a_skipped_judge_metric_is_absent_rather_than_averaged_as_zero() -> None:
    """Averaging a failed judge call in as a zero would read as a quality
    regression - the one thing an evaluation framework must never invent."""
    from app.modules.evaluation.runner import ItemOutcome

    outcomes = [
        ItemOutcome(item_id=UUID(int=1), metrics={"kind": "answerable", "faithfulness": 1.0}),
        # The judge failed here, so there is no faithfulness key at all.
        ItemOutcome(item_id=UUID(int=2), metrics={"kind": "answerable"}),
    ]
    summary = aggregate(outcomes)
    assert summary["faithfulness"] == pytest.approx(1.0)


def test_aggregate_reports_counts_and_latency_percentiles() -> None:
    from app.modules.evaluation.runner import ItemOutcome

    outcomes = [
        ItemOutcome(
            item_id=UUID(int=index),
            metrics={"kind": "answerable", "answered": 1.0},
            first_token_ms=100 * index,
            total_ms=200 * index,
        )
        for index in range(1, 5)
    ]
    summary = aggregate(outcomes)

    assert summary["counts"]["items"] == 4
    assert summary["counts"]["answerable"] == 4
    assert summary["latency"]["first_token_ms_p50"] == 200.0
    assert summary["latency"]["total_ms_p95"] == 800.0


# --- the Celery entry points ---------------------------------------------------


def test_the_task_entry_points_hand_a_factory_to_the_async_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_async_blocking takes a coroutine FACTORY, not a coroutine.

    This is a regression test for a real bug: both eval tasks passed
    `_generate(...)` rather than `lambda: _generate(...)`, so every run died with
    "'coroutine' object is not callable". The API tests never caught it because
    they replace the task objects with recorders, so the task BODY had no test at
    all until this one.
    """
    import app.workers.tasks.evaluation as tasks

    captured: list[object] = []

    def fake_bridge(make_coroutine: object) -> str:
        captured.append(make_coroutine)
        assert callable(make_coroutine), "the bridge was handed a coroutine, not a factory"
        # Close the coroutine the factory makes, so Python does not warn about it
        # never being awaited.
        coroutine = make_coroutine()  # type: ignore[operator]
        coroutine.close()
        return "ok"

    monkeypatch.setattr(tasks, "run_async_blocking", fake_bridge)

    assert tasks.generate_dataset(str(UUID(int=1)), str(UUID(int=2)), 3, 1) == "ok"
    assert tasks.run_eval(str(UUID(int=1)), str(UUID(int=3)), True) == "ok"
    assert len(captured) == 2
