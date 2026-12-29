"""Test groups 4, 5, 8: the pipeline's decisions, end to end against the database.

Uses the real answer_question generator with a FakeLLM and a fake reranker, so the
control flow - smalltalk shortcut, threshold, error handling, persistence - is the
real one.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.tenancy import tenant_session
from app.modules.generation.citations import FALLBACK_ANSWER
from app.modules.generation.llm import FakeLLM
from app.modules.generation.models import Conversation, Message, MessageSource
from app.modules.generation.pipeline import BotContext, answer_question
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import NoopReranker, Reranker

pytestmark = pytest.mark.db


class ScriptedReranker(Reranker):
    """Assigns a fixed score to everything, so the threshold is under test rather
    than the model."""

    def __init__(self, score: float) -> None:
        self._score = score
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "scripted"

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        self.calls += 1
        for candidate in candidates:
            candidate.rerank_score = self._score
        return list(candidates)


async def _seed_bot(owner: dict[str, Any], *, chunks: int = 3) -> BotContext:
    """A bot with some indexed chunks to retrieve."""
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

        for index in range(chunks):
            document = Document(
                tenant_id=tenant_id,
                kb_id=kb_id,
                source_id=source.id,
                url=None,
                canonical_url=None,
                filename="prospectus.docx",
                title="Prospectus",
                content_hash=f"hash-{index}",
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
                    heading_path=f"Courses > Course {index}",
                    text=f"Course {index} costs {40000 + index * 5000} rupees "
                    f"and runs for {index + 3} months.",
                    token_count=16,
                    embedding=embedder.embed_query("fees for the course"),
                    metadata_={"source_type": "file", "page_start": index + 1},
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
    conversation_id: UUID | None = None,
) -> list[Any]:
    events = []
    async for event in answer_question(
        session_factory,
        tenant_id=UUID(owner["tenant_id"]),
        user_id=UUID(owner["user_id"]),
        bot=bot,
        user_message=message,
        channel="playground",
        conversation_id=conversation_id,
        embedder=FakeEmbedder(),
        reranker=reranker,
        llm=llm,
    ):
        events.append(event)
    return events


def _event_types(events: list[Any]) -> list[str]:
    return [event.type for event in events]


def _final(events: list[Any]) -> dict[str, Any]:
    return next(event.data for event in events if event.type == "final")


# --- group 4: smalltalk short-circuits everything ------------------


async def test_smalltalk_calls_neither_retrieval_nor_the_model(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    llm = FakeLLM()
    reranker = ScriptedReranker(5.0)

    events = await _run(
        session_factory, owner=owner, bot=bot, message="hi", llm=llm, reranker=reranker
    )

    assert _event_types(events) == ["meta", "token", "final", "done"]
    final = _final(events)
    assert final["answer_status"] == "smalltalk"
    assert final["citations"] == []
    # The two expensive things did not happen.
    assert llm.calls == []
    assert reranker.calls == 0

    # And it is still recorded, so the conversation reads back correctly.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        messages = (
            (await session.execute(select(Message).order_by(Message.created_at))).scalars().all()
        )
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].answer_status == "smalltalk"
    assert messages[1].status_reason == "greeting"
    assert messages[1].model is None


# --- group 5: the threshold ----------------------------------------


async def test_below_the_threshold_the_model_is_never_called(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    llm = FakeLLM()
    # Below the configured minimum, whatever it is.
    reranker = ScriptedReranker(get_settings().rerank_min_score - 1.0)

    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="Who won the IPL last year?",
        llm=llm,
        reranker=reranker,
    )

    final = _final(events)
    assert final["answer_status"] == "no_info"
    assert final["status_reason"] == "below_relevance_threshold"
    assert final["answer"] == FALLBACK_ANSWER
    assert final["citations"] == []
    # Retrieval DID run (we need a score to compare), the model did not.
    assert reranker.calls == 1
    assert llm.calls == []


async def test_above_the_threshold_the_model_answers(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    llm = FakeLLM(mode="cited")
    reranker = ScriptedReranker(5.0)

    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee for Course 1?",
        llm=llm,
        reranker=reranker,
    )

    final = _final(events)
    assert final["answer_status"] == "answered"
    assert final["citations"]
    assert any(event.type == "token" for event in events)
    assert llm.calls, "the model should have been called"


# --- persistence --------------------------------------------------------


async def test_an_answer_persists_timings_tokens_cost_and_sources(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    llm = FakeLLM(mode="cited")
    reranker = ScriptedReranker(5.0)

    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee for Course 1?",
        llm=llm,
        reranker=reranker,
    )

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        messages = (
            (await session.execute(select(Message).order_by(Message.created_at))).scalars().all()
        )
        assistant = messages[1]
        sources = (
            (
                await session.execute(
                    select(MessageSource)
                    .where(MessageSource.message_id == assistant.id)
                    .order_by(MessageSource.rank)
                )
            )
            .scalars()
            .all()
        )
        conversations = (await session.execute(select(Conversation))).scalars().all()

    assert len(conversations) == 1
    assert conversations[0].channel == "playground"

    assert assistant.role == "assistant"
    assert assistant.answer_status == "answered"
    assert assistant.model == "fake/chat"
    assert assistant.prompt_version == "answer_v2"
    assert assistant.tokens_in and assistant.tokens_in > 0
    assert assistant.tokens_out and assistant.tokens_out > 0
    assert assistant.cost_inr is not None
    assert assistant.total_ms is not None and assistant.total_ms >= 0
    assert assistant.retrieval_ms is not None
    assert assistant.rerank_ms is not None
    assert assistant.embed_cache_hit is False  # first time through

    assert sources, "the retrieval behind the answer must be recorded"
    assert all(s.rank >= 1 for s in sources)
    assert any(s.in_context for s in sources)
    assert any(s.cited for s in sources)
    # The snapshot is what survives a deleted document.
    assert all(s.title_snapshot == "Prospectus" for s in sources)


async def test_the_second_identical_question_hits_the_embedding_cache(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    reranker = ScriptedReranker(5.0)

    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What are the fees?",
        llm=FakeLLM(mode="cited"),
        reranker=reranker,
    )
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="  what are the FEES?  ",
        llm=FakeLLM(mode="cited"),
        reranker=reranker,
    )

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        assistants = (
            (
                await session.execute(
                    select(Message).where(Message.role == "assistant").order_by(Message.created_at)
                )
            )
            .scalars()
            .all()
        )

    assert assistants[0].embed_cache_hit is False
    assert (
        assistants[1].embed_cache_hit is True
    ), "the same question in different spelling must hit the cache"


async def test_history_is_loaded_and_the_follow_up_is_condensed(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    reranker = ScriptedReranker(5.0)

    first = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee for Course 1?",
        llm=FakeLLM(mode="cited"),
        reranker=reranker,
    )
    conversation_id = UUID(next(e.data["conversation_id"] for e in first if e.type == "meta"))

    follow_up_llm = FakeLLM(mode="cited")
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="Can I pay it in instalments?",
        llm=follow_up_llm,
        reranker=reranker,
        conversation_id=conversation_id,
    )

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        users = (
            (
                await session.execute(
                    select(Message).where(Message.role == "user").order_by(Message.created_at)
                )
            )
            .scalars()
            .all()
        )

    # The first turn had no history, so nothing to condense.
    assert users[0].condensed_query is None
    # The second did.
    assert users[1].condensed_query is not None
    assert users[1].condensed_query.startswith("condensed:")


# --- group 8: LLM errors ----------------------------------------------------


async def test_an_llm_timeout_becomes_a_friendly_error(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    llm = FakeLLM(mode="timeout")
    reranker = ScriptedReranker(5.0)

    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=llm,
        reranker=reranker,
    )

    assert _event_types(events)[-2:] == ["error", "done"]
    error = next(e.data for e in events if e.type == "error")
    assert error["code"] == "llm_timeout"
    # Nothing technical reaches the user.
    assert "Timeout" not in error["message"]
    assert "Traceback" not in error["message"]
    assert "try again" in error["message"].lower()

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        assistant = await session.scalar(select(Message).where(Message.role == "assistant"))
    assert assistant is not None
    assert assistant.answer_status == "error"
    assert assistant.status_reason == "llm_timeout"
    # The stored text is the friendly one, since that is what the user saw.
    assert "try again" in assistant.content.lower()


async def test_an_uncited_answer_is_replaced_by_the_fallback_end_to_end(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    llm = FakeLLM(mode="uncited")
    reranker = ScriptedReranker(5.0)

    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=llm,
        reranker=reranker,
    )

    final = _final(events)
    assert final["answer"] == FALLBACK_ANSWER
    assert final["answer_status"] == "no_info"
    assert final["status_reason"] == "uncited_answer"
    # The tokens were streamed before validation could run - which is exactly why
    # `final` exists and the UI replaces what it showed.
    assert any(e.type == "token" for e in events)


async def test_invalid_markers_are_stripped_end_to_end(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    llm = FakeLLM(mode="invalid")
    reranker = ScriptedReranker(5.0)

    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=llm,
        reranker=reranker,
    )

    final = _final(events)
    # Every marker pointed at a source that does not exist, so after stripping
    # them the answer has no citations and becomes the fallback.
    assert final["answer_status"] == "no_info"
    assert "[7]" not in final["answer"]
    assert "[9]" not in final["answer"]


# --- group 9: tenant isolation of conversations ----------------------------------


async def test_another_tenants_conversations_are_invisible(
    owner: dict[str, Any], session_factory: Any
) -> None:
    bot = await _seed_bot(owner)
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(5.0),
    )

    from app.modules.tenants.services import create_tenant_with_defaults

    other = await create_tenant_with_defaults(
        name="Nosy Institute", owner_email="nosy-rag@example.com"
    )

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        mine = (await session.execute(select(Conversation))).scalars().all()
    async with tenant_session(other.tenant_id) as session:
        theirs = (await session.execute(select(Conversation))).scalars().all()
        their_messages = (await session.execute(select(Message))).scalars().all()
        their_sources = (await session.execute(select(MessageSource))).scalars().all()

    assert len(mine) == 1
    assert theirs == []
    assert their_messages == []
    assert their_sources == []


async def test_a_conversation_id_from_another_tenant_starts_a_new_conversation(
    owner: dict[str, Any], session_factory: Any
) -> None:
    """Not an error: RLS already hid it, and 'that id does not exist here' must
    not be distinguishable from 'that id never existed'."""
    bot = await _seed_bot(owner)
    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee?",
        llm=FakeLLM(mode="cited"),
        reranker=ScriptedReranker(5.0),
        conversation_id=uuid4(),
    )
    meta = next(e.data for e in events if e.type == "meta")
    assert meta["conversation_id"]
    assert _final(events)["answer_status"] == "answered"


# --- the relevance gate, through the real noop path -----------------------------
#
# The unit tests in test_relevance_gate.py cover the decision; these two cover the
# WIRING, which is where the original bug lived: the gate function was fine, the
# pipeline compared the wrong number against it.


async def test_the_dense_gate_refuses_without_calling_the_model(
    owner: dict[str, Any], session_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RERANKER=noop: nothing rescored anything, so dense similarity decides.

    The seeded chunks are all embedded from "fees for the course", so a question
    about something else is far away from every one of them.
    """
    monkeypatch.setenv("RETRIEVAL_MIN_DENSE_SIMILARITY", "0.9")
    get_settings.cache_clear()
    bot = await _seed_bot(owner)
    llm = FakeLLM()

    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="Who won the IPL last year?",
        llm=llm,
        reranker=NoopReranker(),
    )

    final = _final(events)
    assert final["answer_status"] == "no_info"
    assert final["status_reason"] == "below_relevance_threshold"
    assert llm.calls == []

    tenant_id = UUID(owner["tenant_id"])
    async with tenant_session(tenant_id) as session:
        message = await session.scalar(
            select(Message).where(Message.role == "assistant").order_by(Message.created_at.desc())
        )
    assert message is not None
    assert message.tokens_in == 0
    # The gate recorded what it measured, which is the whole point: a refusal
    # that cannot be explained is indistinguishable from a bug.
    assert message.config_snapshot["gate_metric"] == "dense"
    assert message.config_snapshot["gate_threshold"] == 0.9
    assert message.config_snapshot["keyword_rescue"] is False
    value = message.config_snapshot["gate_value"]
    assert isinstance(value, float) and value < 0.9


async def test_the_dense_gate_answers_a_question_the_chunks_cover(
    owner: dict[str, Any], session_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same path, with a question whose embedding matches the chunks exactly."""
    monkeypatch.setenv("RETRIEVAL_MIN_DENSE_SIMILARITY", "0.9")
    get_settings.cache_clear()
    bot = await _seed_bot(owner)
    llm = FakeLLM()

    events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        # The exact text the chunks were embedded from: similarity 1.0.
        message="fees for the course",
        llm=llm,
        reranker=NoopReranker(),
    )

    final = _final(events)
    assert final["answer_status"] == "answered"
    assert len(llm.calls) == 1

    tenant_id = UUID(owner["tenant_id"])
    async with tenant_session(tenant_id) as session:
        message = await session.scalar(
            select(Message).where(Message.role == "assistant").order_by(Message.created_at.desc())
        )
    assert message is not None
    assert message.config_snapshot["gate_metric"] == "dense"
    assert float(message.config_snapshot["gate_value"]) == pytest.approx(1.0, abs=1e-3)


# --- the welcome message must never reach the model ------------------------------


async def test_the_welcome_message_is_never_part_of_the_llm_history(
    owner: dict[str, Any], session_factory: Any
) -> None:
    """A conversation that opens with "hi".

    The greeting is answered from the bot's configuration, and that configured
    welcome begins "Hello!". If it stayed in history, the next answer would be
    written by a model that has just been shown its own voice greeting - which is
    how "Hello!" ended up in front of every answer.
    """
    bot = await _seed_bot(owner)
    welcome = "Hello! I can answer questions about our courses, fees and admissions."
    bot.config = {"welcome_message": welcome}

    greeting_events = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="hi",
        llm=FakeLLM(),
        reranker=ScriptedReranker(5.0),
    )
    assert _final(greeting_events)["answer"] == welcome
    assert _final(greeting_events)["answer_status"] == "smalltalk"
    conversation_id = UUID(greeting_events[0].data["conversation_id"])

    llm = FakeLLM()
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee for course 1?",
        llm=llm,
        reranker=ScriptedReranker(5.0),
        conversation_id=conversation_id,
    )

    assert len(llm.calls) == 1
    sent = "\n".join(message.content for message in llm.calls[0])
    assert welcome not in sent
    assert "Hello!" not in sent
    # The user's own "hi" goes with it: a question with no answer after it reads
    # as one we failed to answer.
    assert not any(m.content.strip().lower() == "hi" for m in llm.calls[0])


async def test_a_real_exchange_does_stay_in_history(
    owner: dict[str, Any], session_factory: Any
) -> None:
    """The counterpart: dropping smalltalk must not drop actual conversation."""
    bot = await _seed_bot(owner)
    first = await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="What is the fee for course 1?",
        llm=FakeLLM(),
        reranker=ScriptedReranker(5.0),
    )
    conversation_id = UUID(first[0].data["conversation_id"])

    llm = FakeLLM()
    await _run(
        session_factory,
        owner=owner,
        bot=bot,
        message="How long does it run?",
        llm=llm,
        reranker=ScriptedReranker(5.0),
        conversation_id=conversation_id,
    )

    sent = "\n".join(message.content for message in llm.calls[0])
    assert "What is the fee for course 1?" in sent
