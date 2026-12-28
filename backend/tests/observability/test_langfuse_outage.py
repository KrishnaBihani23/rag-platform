"""Test group 2 (part): Langfuse being down must cost a chat nothing.

This is the property that justifies the whole buffered design in trace.py. If the
pipeline called the SDK inline, every observation would be a place where a DNS
failure, a full queue or an expired key could surface into somebody's answer.

The host used is 203.0.113.1 - TEST-NET-3 from RFC 5737, reserved for
documentation and guaranteed not to be routable. A made-up hostname would be
answered by some ISPs' wildcard DNS, and a localhost port would be refused
instantly rather than hanging, which is the easy case rather than the bad one.
"""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.observability.exporter import get_exporter, set_exporter
from app.core.observability.trace import RequestTrace
from app.core.tenancy import tenant_session
from app.modules.generation.llm import FakeLLM
from app.modules.generation.models import Message
from app.modules.generation.pipeline import BotContext, answer_question
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import Reranker

# Reserved for documentation (RFC 5737) and not routable from anywhere.
UNREACHABLE_HOST = "https://203.0.113.1:65500"

# A chat may not wait on telemetry. Both the export and the flush run on a
# daemon thread with a deadline (EXPORT_TIMEOUT_S / FLUSH_TIMEOUT_S), so the
# bound here is that deadline plus room for scheduling noise. Without those
# deadlines the SDK's first attempt against an unroutable address blocks for
# about six seconds and the shutdown flush for tens of seconds.
MAX_TRACING_OVERHEAD_S = 5.0


class ScriptedReranker(Reranker):
    @property
    def model_name(self) -> str:
        return "scripted"

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        for candidate in candidates:
            candidate.rerank_score = 9.0
        return list(candidates)


@pytest.fixture
def _unreachable_langfuse(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-not-a-real-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("LANGFUSE_HOST", UNREACHABLE_HOST)
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "1.0")
    get_settings.cache_clear()
    # Cleared so the real LangfuseExporter is built, pointed at nowhere.
    set_exporter(None)
    try:
        yield
    finally:
        set_exporter(None)
        get_settings.cache_clear()


@pytest.mark.usefixtures("_unreachable_langfuse")
def test_exporting_to_an_unreachable_host_returns_rather_than_raising() -> None:
    """The exporter swallows its own failures. Nothing above it has to know.

    This asserts only that it RETURNS. export() is deliberately unbounded - it is
    finalise() that puts it on a thread with a deadline - so timing it here would
    be testing the wrong function. An earlier version did exactly that and went
    flaky whenever the suite was under load.
    """
    exporter = get_exporter()
    trace = RequestTrace(name="chat")
    with trace.observe("embed_query") as step:
        step.set(cache_hit=False)
    trace.finish()

    # Must not raise, whatever the SDK does underneath.
    exporter.export(trace)


@pytest.mark.usefixtures("_unreachable_langfuse")
def test_finalise_gives_up_on_a_dead_host_within_its_deadline() -> None:
    """THE latency guarantee, asserted on the function that actually makes it.

    finalise() runs the export on a daemon thread and waits EXPORT_TIMEOUT_S. An
    unbounded export against an unroutable address blocks for about six seconds,
    which would be six seconds of dead air before the stream's `done` frame on
    every single answer.
    """
    from app.core.observability.chat import EXPORT_TIMEOUT_S, finalise

    trace = RequestTrace(name="chat")
    with trace.observe("embed_query"):
        pass

    started = time.monotonic()
    finalise(trace)
    elapsed = time.monotonic() - started

    # The deadline plus room for thread scheduling under a loaded test run.
    assert (
        elapsed < EXPORT_TIMEOUT_S + 3.0
    ), f"finalise blocked for {elapsed:.1f}s against a dead host"


@pytest.mark.usefixtures("_unreachable_langfuse")
def test_flushing_an_unreachable_host_does_not_raise() -> None:
    """Flush runs on shutdown. A process that cannot exit because telemetry is
    down is worse than a process with no telemetry."""
    from app.core.observability.exporter import flush_traces

    exporter = get_exporter()
    trace = RequestTrace(name="chat", trace_id=uuid4().hex)
    trace.finish()
    exporter.export(trace)

    started = time.monotonic()
    flush_traces()
    assert time.monotonic() - started < MAX_TRACING_OVERHEAD_S


@pytest.mark.db
@pytest.mark.usefixtures("_unreachable_langfuse")
async def test_a_chat_still_answers_when_langfuse_is_unreachable(
    session_factory: async_sessionmaker[AsyncSession], owner: dict[str, Any]
) -> None:
    """End to end: the user gets their answer, and the row is written."""
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    embedder = FakeEmbedder()

    async with tenant_session(tenant_id) as session:
        from app.modules.tenants.models import Bot

        bot_row = await session.scalar(select(Bot).where(Bot.kb_id == kb_id))
        assert bot_row is not None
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
        session.add(
            Chunk(
                tenant_id=tenant_id,
                kb_id=kb_id,
                document_id=document.id,
                ordinal=0,
                heading_path="Courses > Full Stack Java",
                text="The Full Stack Java course costs 45000 rupees.",
                token_count=12,
                embedding=embedder.embed_query("fees"),
                metadata_={"source_type": "file", "page_start": 1},
                flags=[],
                index_version=1,
            )
        )
        await session.flush()
        bot = BotContext(
            bot_id=bot_row.id,
            kb_id=kb_id,
            name=bot_row.name,
            institute_name="Demo Tech Academy",
            index_version=1,
            config={},
        )

    started = time.monotonic()
    events = []
    async for event in answer_question(
        session_factory,
        tenant_id=tenant_id,
        user_id=UUID(owner["user_id"]),
        bot=bot,
        user_message="What is the fee?",
        channel="playground",
        embedder=FakeEmbedder(),
        reranker=ScriptedReranker(),
        llm=FakeLLM(mode="cited"),
    ):
        events.append(event)
    elapsed = time.monotonic() - started

    final = next(e.data for e in events if e.type == "final")
    assert final["answer_status"] == "answered"
    assert final["citations"]
    assert [e.type for e in events][-1] == "done"

    # The whole answer, including the doomed export, well inside the budget.
    assert (
        elapsed < MAX_TRACING_OVERHEAD_S * 2
    ), f"a chat took {elapsed:.1f}s with Langfuse unreachable"

    # And the turn was still recorded, with the trace id we minted - the trace
    # simply never arrived.
    async with tenant_session(tenant_id) as session:
        message = await session.scalar(
            select(Message).where(Message.role == "assistant").order_by(Message.created_at.desc())
        )
    assert message is not None
    assert message.answer_status == "answered"
