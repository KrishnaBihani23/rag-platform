"""answer_question: the whole RAG engine as one async generator of events.

Transport-independent on purpose. The dashboard playground consumes it over SSE
today; the public widget (day 15) and the server API will consume the same
generator. Nothing in here knows what HTTP is, which is the only way those three
can share behaviour rather than drift apart.

The event sequence is:

    meta   {conversation_id, message_id}
    token  {text}            zero or more
    final  {answer, citations, answer_status, ...}
    done   {}

or, on failure:

    meta, error {code, message}, done

`final` exists separately from the tokens because the answer the user keeps is
not necessarily the answer that was streamed: citation validation can renumber
the markers, or replace the whole thing with the fallback. The UI renders the
streamed text for immediacy and then replaces it with `final`.

LOGGING: ids, statuses and timings only. The user's question and the bot's answer
are never logged at INFO - they are in the database, where tenant isolation
applies to them, rather than in a log aggregator where it does not.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import structlog
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.tenancy import SessionFactory, tenant_session
from app.modules.generation.citations import (
    FALLBACK_ANSWER,
    ValidatedAnswer,
    validate_citations,
)
from app.modules.generation.condense import condense_question
from app.modules.generation.context import BuiltContext, build_context
from app.modules.generation.llm import LLM, ChatMessage, LLMError, StreamResult
from app.modules.generation.models import Conversation, Message, MessageSource
from app.modules.generation.prompt import PROMPT_VERSION, render_answer_prompt
from app.modules.generation.smalltalk import detect_smalltalk
from app.modules.ingestion.embedding import Embedder
from app.modules.retrieval.cache import get_cached_query_embedding, store_query_embedding
from app.modules.retrieval.hybrid import Candidate, RetrievalResult, hybrid_search
from app.modules.retrieval.rerank import Reranker

logger = structlog.get_logger(__name__)


@dataclass
class BotContext:
    """Everything the pipeline needs about the bot being talked to."""

    bot_id: UUID
    kb_id: UUID
    name: str
    institute_name: str
    index_version: int = 1
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def fallback_answer(self) -> str:
        return str(self.config.get("fallback_message") or FALLBACK_ANSWER)

    @property
    def tone(self) -> str:
        return str(
            self.config.get("tone")
            or "You are warm, concise and practical, like a helpful front-desk assistant."
        )


@dataclass
class Timings:
    embed_ms: int = 0
    retrieval_ms: int = 0
    rerank_ms: int = 0
    llm_ms: int = 0
    ttft_ms: int | None = None
    total_ms: int = 0


@dataclass
class AnswerEvent:
    type: str
    data: dict[str, Any]


def _cost_inr(tokens_in: int, tokens_out: int) -> Decimal:
    """Cost from measured token counts and the configured INR prices.

    Returns exactly 0 when the prices are unset rather than guessing: a wrong
    number in a cost column is worse than a visible zero.
    """
    settings = get_settings()
    rupees = (
        tokens_in * settings.llm_price_input_inr_per_1m
        + tokens_out * settings.llm_price_output_inr_per_1m
    ) / 1_000_000
    return Decimal(f"{rupees:.6f}")


async def _load_history(
    session: AsyncSession, conversation_id: UUID, turns: int
) -> list[ChatMessage]:
    """The last `turns` user/assistant exchanges, oldest first."""
    rows = (
        (
            await session.execute(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.desc())
                .limit(turns * 2)
            )
        )
        .scalars()
        .all()
    )
    return [ChatMessage(role=row.role, content=row.content) for row in reversed(rows)]


async def _embed_query(embedder: Embedder, tenant_id: UUID, query: str) -> tuple[list[float], bool]:
    """The query vector and whether it came from the cache."""
    cached = await get_cached_query_embedding(tenant_id, embedder.model_name, query)
    if cached is not None:
        return cached, True
    vector = await asyncio.to_thread(embedder.embed_query, query)
    await store_query_embedding(tenant_id, embedder.model_name, query, vector)
    return vector, False


@dataclass
class _Persisted:
    conversation_id: UUID
    user_message_id: UUID
    assistant_message_id: UUID


async def _open_conversation(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    bot: BotContext,
    channel: str,
    conversation_id: UUID | None,
    visitor_id: str | None,
) -> UUID:
    if conversation_id is not None:
        existing = await session.scalar(
            select(Conversation.id).where(Conversation.id == conversation_id)
        )
        if existing is not None:
            return conversation_id
        # An id for a conversation this tenant cannot see is treated as absent
        # rather than as an error: RLS already hid it, and the caller gets a new
        # conversation instead of a leak about whether that id exists.

    from datetime import UTC, datetime

    now = datetime.now(UTC)
    conversation = Conversation(
        tenant_id=tenant_id,
        bot_id=bot.bot_id,
        channel=channel,
        visitor_id=visitor_id,
        started_at=now,
        last_message_at=now,
    )
    session.add(conversation)
    await session.flush()
    return conversation.id


async def answer_question(
    session_factory: SessionFactory,
    *,
    tenant_id: UUID,
    user_id: UUID | None,
    bot: BotContext,
    user_message: str,
    channel: str,
    conversation_id: UUID | None = None,
    visitor_id: str | None = None,
    embedder: Embedder,
    reranker: Reranker,
    llm: LLM,
) -> AsyncIterator[AnswerEvent]:
    """Answers one question, yielding events as it goes.

    Takes a session FACTORY, not a session: the work spans several transactions
    and a long LLM stream, and holding one open across a network call to a model
    would pin a database connection for the whole answer.
    """
    settings = get_settings()
    started = time.monotonic()
    timings = Timings()
    log = logger.bind(tenant_id=str(tenant_id), bot_id=str(bot.bot_id), channel=channel)

    # --- conversation and the user's turn -----------------------------
    async with tenant_session(tenant_id, user_id, session_factory=session_factory) as session:
        conversation_id = await _open_conversation(
            session,
            tenant_id=tenant_id,
            bot=bot,
            channel=channel,
            conversation_id=conversation_id,
            visitor_id=visitor_id,
        )
        history = await _load_history(session, conversation_id, settings.rag_history_turns)

    user_message_id = uuid4()
    assistant_message_id = uuid4()
    yield AnswerEvent(
        "meta",
        {
            "conversation_id": str(conversation_id),
            "message_id": str(assistant_message_id),
            "user_message_id": str(user_message_id),
        },
    )

    # --- smalltalk: no retrieval, no model ------------------------------
    smalltalk = detect_smalltalk(user_message, bot.config)
    if smalltalk is not None:
        timings.total_ms = int((time.monotonic() - started) * 1000)
        await _persist(
            session_factory,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            user_message=user_message,
            condensed_query=None,
            answer=ValidatedAnswer(text=smalltalk.reply, answer_status="smalltalk"),
            context=BuiltContext(),
            retrieval=RetrievalResult(),
            reranked=[],
            timings=timings,
            model=None,
            tokens_in=0,
            tokens_out=0,
            embed_cache_hit=None,
            status_reason=smalltalk.kind,
        )
        log.info("answer_smalltalk", kind=smalltalk.kind, total_ms=timings.total_ms)
        yield AnswerEvent("token", {"text": smalltalk.reply})
        yield AnswerEvent(
            "final",
            {
                "answer": smalltalk.reply,
                "citations": [],
                "answer_status": "smalltalk",
                "message_id": str(assistant_message_id),
            },
        )
        yield AnswerEvent("done", {})
        return

    # --- condense a follow-up ------------------------------------------
    condensed = await condense_question(
        llm, history, user_message, turns=settings.rag_history_turns
    )
    search_query = condensed or user_message

    try:
        # --- embed -----------------------------------------------------
        embed_started = time.monotonic()
        query_vector, cache_hit = await _embed_query(embedder, tenant_id, search_query)
        timings.embed_ms = int((time.monotonic() - embed_started) * 1000)

        # --- retrieve + fuse --------------------------------------------
        async with tenant_session(tenant_id, user_id, session_factory=session_factory) as session:
            retrieval = await hybrid_search(
                session,
                tenant_id=tenant_id,
                kb_id=bot.kb_id,
                index_version=bot.index_version,
                query=search_query,
                query_vector=query_vector,
            )
        timings.retrieval_ms = retrieval.retrieval_ms

        # --- rerank -----------------------------------------------------
        outcome = await asyncio.to_thread(reranker.rerank_timed, search_query, retrieval.fused)
        timings.rerank_ms = outcome.rerank_ms
        reranked = outcome.candidates

        log.info(
            "answer_retrieved",
            candidates=len(retrieval.fused),
            best_rerank_score=outcome.best_score,
            embed_cache_hit=cache_hit,
            embed_ms=timings.embed_ms,
            retrieval_ms=timings.retrieval_ms,
            rerank_ms=timings.rerank_ms,
        )

        # --- the threshold: below it, the model is never called ----------
        best = outcome.best_score
        if not reranked or best is None or best < settings.rerank_min_score:
            timings.total_ms = int((time.monotonic() - started) * 1000)
            answer = ValidatedAnswer(
                text=bot.fallback_answer,
                answer_status="no_info",
                status_reason="below_threshold",
            )
            await _persist(
                session_factory,
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
                user_message=user_message,
                condensed_query=condensed,
                answer=answer,
                context=BuiltContext(),
                retrieval=retrieval,
                reranked=reranked[: settings.rag_context_k],
                timings=timings,
                model=None,
                tokens_in=0,
                tokens_out=0,
                embed_cache_hit=cache_hit,
                status_reason="below_threshold",
            )
            log.info("answer_no_info", best_rerank_score=best, total_ms=timings.total_ms)
            yield AnswerEvent("token", {"text": answer.text})
            yield AnswerEvent(
                "final",
                {
                    "answer": answer.text,
                    "citations": [],
                    "answer_status": "no_info",
                    "status_reason": "below_threshold",
                    "message_id": str(assistant_message_id),
                },
            )
            yield AnswerEvent("done", {})
            return

        # --- context ------------------------------------------------------
        context = build_context(reranked)

        # --- stream the answer ----------------------------------------------
        messages = render_answer_prompt(
            bot_name=bot.name,
            institute_name=bot.institute_name,
            tone=bot.tone,
            sources=context.text,
            history=history,
            question=user_message,
        )

        result = StreamResult()
        llm_started = time.monotonic()
        streamed: list[str] = []
        try:
            async for delta in llm.stream(messages, result=result):
                if timings.ttft_ms is None:
                    timings.ttft_ms = int((time.monotonic() - llm_started) * 1000)
                streamed.append(delta)
                yield AnswerEvent("token", {"text": delta})
        except asyncio.CancelledError:
            # The client hung up. Record what happened and re-raise so the task
            # actually stops - the LLM stream is cancelled with it.
            timings.llm_ms = int((time.monotonic() - llm_started) * 1000)
            timings.total_ms = int((time.monotonic() - started) * 1000)
            await _persist(
                session_factory,
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
                user_message=user_message,
                condensed_query=condensed,
                answer=ValidatedAnswer(
                    text="".join(streamed).strip(),
                    answer_status="error",
                    status_reason="client_disconnected",
                ),
                context=context,
                retrieval=retrieval,
                reranked=reranked,
                timings=timings,
                model=llm.model_name,
                tokens_in=result.usage.tokens_in,
                tokens_out=result.usage.tokens_out,
                embed_cache_hit=cache_hit,
                status_reason="client_disconnected",
            )
            log.info("answer_client_disconnected", total_ms=timings.total_ms)
            raise

        timings.llm_ms = int((time.monotonic() - llm_started) * 1000)

        # --- validate citations ----------------------------------------------
        answer = validate_citations(
            result.text or "".join(streamed),
            context.candidates,
            fallback=bot.fallback_answer,
        )
        timings.total_ms = int((time.monotonic() - started) * 1000)

        await _persist(
            session_factory,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            user_message=user_message,
            condensed_query=condensed,
            answer=answer,
            context=context,
            retrieval=retrieval,
            reranked=reranked,
            timings=timings,
            model=llm.model_name,
            tokens_in=result.usage.tokens_in,
            tokens_out=result.usage.tokens_out,
            embed_cache_hit=cache_hit,
            status_reason=answer.status_reason,
        )

        log.info(
            "answer_done",
            answer_status=answer.answer_status,
            status_reason=answer.status_reason,
            citations=len(answer.citations),
            sources_in_context=context.source_count,
            tokens_in=result.usage.tokens_in,
            tokens_out=result.usage.tokens_out,
            ttft_ms=timings.ttft_ms,
            llm_ms=timings.llm_ms,
            total_ms=timings.total_ms,
            embed_cache_hit=cache_hit,
        )

        yield AnswerEvent(
            "final",
            {
                "answer": answer.text,
                "citations": [asdict(c) for c in answer.citations],
                "answer_status": answer.answer_status,
                "status_reason": answer.status_reason,
                "message_id": str(assistant_message_id),
            },
        )
        yield AnswerEvent("done", {})

    except LLMError as exc:
        timings.total_ms = int((time.monotonic() - started) * 1000)
        friendly = "Sorry, I could not answer that just now. Please try again in a moment."
        await _persist(
            session_factory,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            user_message=user_message,
            condensed_query=condensed,
            answer=ValidatedAnswer(text=friendly, answer_status="error", status_reason=exc.code),
            context=BuiltContext(),
            retrieval=RetrievalResult(),
            reranked=[],
            timings=timings,
            model=llm.model_name,
            tokens_in=0,
            tokens_out=0,
            embed_cache_hit=None,
            status_reason=exc.code,
        )
        # The code, never the provider's message: that can contain a URL, a
        # request id or a fragment of the prompt.
        log.warning("answer_llm_error", code=exc.code, total_ms=timings.total_ms)
        yield AnswerEvent("error", {"code": exc.code, "message": friendly})
        yield AnswerEvent("done", {})


async def _persist(
    session_factory: SessionFactory,
    *,
    tenant_id: UUID,
    user_id: UUID | None,
    conversation_id: UUID,
    user_message_id: UUID,
    assistant_message_id: UUID,
    user_message: str,
    condensed_query: str | None,
    answer: ValidatedAnswer,
    context: BuiltContext,
    retrieval: RetrievalResult,
    reranked: list[Candidate],
    timings: Timings,
    model: str | None,
    tokens_in: int,
    tokens_out: int,
    embed_cache_hit: bool | None,
    status_reason: str | None,
) -> None:
    """Writes the turn: the question, the answer, and the retrieval behind it."""
    from datetime import UTC, datetime

    settings = get_settings()
    in_context_ids = {str(c.chunk_id) for c in context.candidates}
    cited_ids = set(answer.cited_chunk_ids)

    async with tenant_session(tenant_id, user_id, session_factory=session_factory) as session:
        session.add(
            Message(
                id=user_message_id,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                role="user",
                content=user_message,
                condensed_query=condensed_query,
            )
        )
        session.add(
            Message(
                id=assistant_message_id,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                role="assistant",
                content=answer.text,
                condensed_query=None,
                answer_status=answer.answer_status,
                status_reason=status_reason,
                model=model,
                prompt_version=PROMPT_VERSION,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_inr=_cost_inr(tokens_in, tokens_out),
                ttft_ms=timings.ttft_ms,
                total_ms=timings.total_ms,
                embed_ms=timings.embed_ms,
                retrieval_ms=timings.retrieval_ms,
                rerank_ms=timings.rerank_ms,
                llm_ms=timings.llm_ms,
                embed_cache_hit=embed_cache_hit,
            )
        )
        await session.flush()

        # Every candidate that reached the reranker's top-k is recorded, not just
        # the cited ones: "why was this NOT cited" is the more common question.
        for position, candidate in enumerate(reranked[: settings.rag_context_k], start=1):
            session.add(
                MessageSource(
                    tenant_id=tenant_id,
                    message_id=assistant_message_id,
                    chunk_id=candidate.chunk_id,
                    document_id=candidate.document_id,
                    title_snapshot=candidate.title,
                    url_snapshot=candidate.url,
                    rank=position,
                    dense_score=candidate.dense_score,
                    keyword_score=candidate.keyword_score,
                    rerank_score=candidate.rerank_score,
                    in_context=str(candidate.chunk_id) in in_context_ids,
                    cited=str(candidate.chunk_id) in cited_ids,
                )
            )

        await session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(last_message_at=datetime.now(UTC))
        )
