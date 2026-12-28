"""Test group 2: the trace a chat produces.

Asserted against MemoryExporter, which implements the same interface the real
exporter is handed - so these tests check the structure that actually gets sent,
without a network and without a mock SDK.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.observability.chat import subject_hash, trace_url
from app.core.observability.exporter import MemoryExporter, set_exporter
from app.core.tenancy import tenant_session
from app.modules.generation.llm import FakeLLM
from app.modules.generation.models import Message
from app.modules.generation.pipeline import BotContext, answer_question
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import Reranker

pytestmark = pytest.mark.db


class ScriptedReranker(Reranker):
    def __init__(self, score: float) -> None:
        self._score = score

    @property
    def model_name(self) -> str:
        return "scripted"

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        for candidate in candidates:
            candidate.rerank_score = self._score
        return list(candidates)


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Tracing on, with an in-memory destination."""
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "1.0")
    monkeypatch.setenv("LANGFUSE_CAPTURE_CONTENT", "true")
    get_settings.cache_clear()

    memory = MemoryExporter()
    set_exporter(memory)
    try:
        yield memory
    finally:
        set_exporter(None)
        get_settings.cache_clear()


async def _seed_bot(owner: dict[str, Any], *, chunks: int = 3) -> BotContext:
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    embedder = FakeEmbedder()

    async with tenant_session(tenant_id) as session:
        from app.modules.tenants.models import Bot

        bot = await session.scalar(select(Bot).where(Bot.kb_id == kb_id))
        assert bot is not None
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
        for index in range(chunks):
            session.add(
                Chunk(
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    document_id=document.id,
                    ordinal=index,
                    heading_path=f"Courses > Course {index}",
                    text=f"Course {index} costs {40000 + index * 1000} rupees. "
                    "Call 9876543210 or write to admissions@demotech.example.",
                    token_count=20,
                    embedding=embedder.embed_query("fees"),
                    metadata_={"source_type": "file", "page_start": 1},
                    flags=[],
                    index_version=1,
                )
            )
        await session.flush()
        return BotContext(
            bot_id=bot.id,
            kb_id=kb_id,
            name=bot.name,
            institute_name="Demo Tech Academy",
            index_version=1,
            config={},
        )


async def _run(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    owner: dict[str, Any],
    bot: BotContext,
    message: str,
    llm: FakeLLM,
    reranker: Reranker,
) -> list[Any]:
    events = []
    async for event in answer_question(
        session_factory,
        tenant_id=UUID(owner["tenant_id"]),
        user_id=UUID(owner["user_id"]),
        bot=bot,
        user_message=message,
        channel="playground",
        embedder=FakeEmbedder(),
        reranker=reranker,
        llm=llm,
    ):
        events.append(event)
    return events


# --- the observation tree ---------------------------------------------------


async def test_a_normal_answer_produces_the_expected_observation_tree(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
) -> None:
    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )

    assert len(exporter.traces) == 1
    trace = exporter.last
    assert trace.name == "chat"

    # The full pipeline, in order. `condense` is absent because there was no
    # history to condense against - the trace shows what ran, not what exists.
    assert exporter.observation_names() == [
        "smalltalk_check",
        "embed_query",
        "retrieve_dense",
        "retrieve_keyword",
        "fuse",
        "rerank",
        "threshold",
        "build_context",
        "generate",
        "validate_citations",
        "persist",
    ]

    kinds = {o["name"]: o["kind"] for o in trace.observations}
    assert kinds["generate"] == "generation"
    assert kinds["rerank"] == "span"

    # Every observation is timed.
    assert all(o["duration_ms"] is not None for o in trace.observations)

    generate = next(o for o in trace.observations if o["name"] == "generate")
    assert generate["usage"]["input_tokens"] > 0
    assert generate["usage"]["output_tokens"] > 0
    # Top level, not inside metadata: PreparedTrace carries model, usage and cost
    # as first-class fields, and only the Langfuse exporter folds cost into
    # metadata (because Langfuse has no cost field we populate).
    assert generate["cost_inr"] is not None
    assert generate["model"] == "fake/chat"


async def test_a_no_info_answer_stops_at_the_threshold(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
) -> None:
    """Below the threshold the model is never called, and the trace must show
    that rather than an empty generation."""
    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="Who won the IPL?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(-50.0),
    )

    names = exporter.observation_names()
    assert names == [
        "smalltalk_check",
        "embed_query",
        "retrieve_dense",
        "retrieve_keyword",
        "fuse",
        "rerank",
        "threshold",
        "persist",
    ]
    assert "generate" not in names
    assert "build_context" not in names

    threshold = next(o for o in exporter.last.observations if o["name"] == "threshold")
    assert threshold["metadata"]["decision"] == "no_info"
    assert threshold["metadata"]["best_score"] == -50.0


async def test_a_smalltalk_answer_traces_only_the_check(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
) -> None:
    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="hi",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )

    assert exporter.observation_names() == ["smalltalk_check", "persist"]
    check = exporter.last.observations[0]
    assert check["metadata"]["matched"] is True
    assert exporter.last.metadata["answer_status"] == "smalltalk"


async def test_the_trace_carries_the_session_user_and_tags(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
) -> None:
    bot = await _seed_bot(owner)
    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )
    conversation_id = next(e.data["conversation_id"] for e in events if e.type == "meta")

    trace = exporter.last
    assert trace.session_id == conversation_id
    assert f"tenant:{owner['tenant_id']}" in trace.tags
    assert f"bot:{bot.bot_id}" in trace.tags
    assert "channel:playground" in trace.tags
    assert "env:test" in trace.tags

    # The user id is a hash, and never the raw id.
    assert trace.user_id == subject_hash(UUID(owner["user_id"]))
    assert trace.user_id != owner["user_id"]
    assert owner["user_id"] not in str(trace.user_id)
    # And no email, in any form.
    assert "@" not in str(trace.user_id)

    # The config snapshot travels as trace metadata, so an old trace can be read
    # against the config that produced it.
    assert trace.metadata["prompt_version"]
    assert trace.metadata["rag_context_k"] == get_settings().rag_context_k


async def test_the_trace_id_is_stored_on_the_message(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
) -> None:
    """The id is minted by us before the row is written, so the dashboard's link
    and the trace that arrives are the same thing."""
    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        message = await session.scalar(
            select(Message).where(Message.role == "assistant").order_by(Message.created_at.desc())
        )
    assert message is not None
    assert message.langfuse_trace_id
    assert message.langfuse_trace_id == exporter.raw[-1].trace_id


# --- content capture --------------------------------------------------------


async def test_captured_content_is_masked(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
) -> None:
    """The chunks carry a phone number and an email, as a scraped "Contact us"
    page would. Neither may reach the vendor."""
    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="call me on 9876543210 or mail priya@example.com",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )

    blob = str(exporter.last)
    assert "9876543210" not in blob
    assert "priya@example.com" not in blob
    assert "admissions@demotech.example" not in blob
    assert "[PHONE]" in blob
    assert "[EMAIL]" in blob
    # The fee survived: it is the fact the trace exists to explain.
    assert "40000" in blob


async def test_with_capture_off_no_text_is_sent_at_all(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ids, scores, counts and timings only - the trace is still useful for
    latency and retrieval debugging, and carries nothing a person said."""
    monkeypatch.setenv("LANGFUSE_CAPTURE_CONTENT", "false")
    get_settings.cache_clear()

    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee for Full Stack Java?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )

    trace = exporter.last
    assert trace.input is None
    assert trace.output is None
    assert all(o["input"] is None and o["output"] is None for o in trace.observations)

    # The question text is nowhere in the payload.
    assert "Full Stack Java" not in str(trace)

    # But the structure survives: this is still a usable latency trace.
    assert exporter.observation_names() == [
        "smalltalk_check",
        "embed_query",
        "retrieve_dense",
        "retrieve_keyword",
        "fuse",
        "rerank",
        "threshold",
        "build_context",
        "generate",
        "validate_citations",
        "persist",
    ]
    rerank = next(o for o in trace.observations if o["name"] == "rerank")
    assert rerank["metadata"]["top"], "chunk ids and scores are not content"


# --- failures ---------------------------------------------------------------


async def test_a_model_failure_is_recorded_on_the_generate_observation(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
) -> None:
    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="timeout"),
        reranker=ScriptedReranker(9.0),
    )

    generate = next(o for o in exporter.last.observations if o["name"] == "generate")
    assert generate["level"] == "ERROR"
    assert generate["status_message"]
    assert generate["metadata"]["error_code"]
    # Not on the trace at large: "the model timed out" and "retrieval found
    # nothing" have to be one glance apart.
    threshold = next(o for o in exporter.last.observations if o["name"] == "threshold")
    assert threshold["level"] == "DEFAULT"


async def test_an_error_is_traced_even_when_sampling_is_off(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end, through the real pipeline: the sampling rule has to survive
    contact with the code that uses it."""
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0.0")
    get_settings.cache_clear()

    bot = await _seed_bot(owner)

    # A successful answer at rate 0.0 is not traced.
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )
    assert exporter.traces == []

    # A failure at the same rate is.
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="timeout"),
        reranker=ScriptedReranker(9.0),
    )
    assert len(exporter.traces) == 1
    assert exporter.last.metadata["answer_status"] == "error"


async def test_a_sampled_out_answer_stores_no_trace_id(
    session_factory: async_sessionmaker[AsyncSession],
    owner: dict[str, Any],
    exporter: MemoryExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A message row holding an id for a trace that was never sent would be a
    link to nowhere, and the dashboard would offer it."""
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0.0")
    get_settings.cache_clear()

    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(9.0),
    )

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        message = await session.scalar(
            select(Message).where(Message.role == "assistant").order_by(Message.created_at.desc())
        )
    assert message is not None
    assert message.langfuse_trace_id is None


# --- the trace link ---------------------------------------------------------


def test_the_trace_link_is_hidden_unless_explicitly_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHOW_TRACE_LINKS", "false")
    get_settings.cache_clear()
    assert trace_url(uuid4().hex) is None

    monkeypatch.setenv("SHOW_TRACE_LINKS", "true")
    monkeypatch.setenv("LANGFUSE_HOST", "https://us.cloud.langfuse.com")
    get_settings.cache_clear()
    link = trace_url("abc123")
    assert link == "https://us.cloud.langfuse.com/trace/abc123"
