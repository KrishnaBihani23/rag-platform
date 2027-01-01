"""answer_question: the whole RAG engine as one async generator of events.

Transport-independent on purpose. The dashboard playground consumes it over SSE
today; the public widget (day 15) and the server API will consume the same
generator. Nothing in here knows what HTTP is, which is the only way those three
can share behaviour rather than drift apart.

The event sequence is:

    meta   {conversation_id, message_id}
    status {stage}           zero or more: searching -> reading -> writing
    token  {text}            zero or more
    final  {answer, citations, answer_status, ...}
    done   {}

or, on failure:

    meta, error {code, message}, done

`status` events exist because the work before the first token is not fast: the
embedding, both searches and the cross-encoder together run to well over a
second, and a user staring at an idle box assumes the thing is broken. They carry
a coarse stage name rather than a percentage - a fake progress bar is worse than
an honest label.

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
from app.core.observability.chat import build_chat_trace, finalise
from app.core.observability.trace import RequestTrace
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
from app.modules.generation.snapshot import RuntimeFacts, config_snapshot
from app.modules.ingestion.embedding import Embedder
from app.modules.retrieval.cache import get_cached_query_embedding, store_query_embedding
from app.modules.retrieval.gate import GateDecision, evaluate_gate
from app.modules.retrieval.hybrid import Candidate, RetrievalResult, hybrid_search
from app.modules.retrieval.query_rewrite import rewrite_for_retrieval
from app.modules.retrieval.rerank import Reranker

logger = structlog.get_logger(__name__)

# How many retrieved-but-unused candidates are kept per answer, for answering
# "why was the right chunk not used?".
MAX_NEAR_MISS_SOURCES = 10

# How much of a chunk's text is snapshotted onto its message_sources row. Enough
# to recognise the chunk; not so much that history duplicates the corpus.
SNIPPET_CHARS = 300


@dataclass
class BotContext:
    """Everything the pipeline needs about the bot being talked to."""

    bot_id: UUID
    kb_id: UUID
    name: str
    institute_name: str
    index_version: int = 1
    config: dict[str, Any] = field(default_factory=dict)
    # The knowledge base's own pipeline_config. Carried here because the relevance
    # gate's threshold and hard floor are calibrated PER KNOWLEDGE BASE and live
    # in it: the shipped default was calibrated on one demo institute's corpus,
    # which is exactly the sort of number that does not transfer.
    pipeline_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # The bot's configured institute name wins over the tenant's account
        # name. They start identical (it is defaulted from the tenant at signup)
        # and diverge the moment an owner corrects the spelling or switches to the
        # acronym everyone actually uses - which is the one that appears in their
        # own pages, and therefore the one retrieval needs.
        configured = self.config.get("institute_name")
        if isinstance(configured, str) and configured.strip():
            self.institute_name = configured.strip()

    @property
    def institute_aliases(self) -> list[str]:
        raw = self.config.get("institute_aliases")
        if not isinstance(raw, list):
            return []
        return [str(item).strip() for item in raw if str(item).strip()]

    @property
    def institute_type(self) -> str:
        """college / coaching / training / school / other.

        Defaults to 'college' rather than 'training': the welcome message shipped
        talking about "batch timings", which is a coaching-class idea and reads as
        obviously wrong on a college site - the first thing a visitor sees, and
        wrong.
        """
        value = self.config.get("institute_type")
        return str(value) if isinstance(value, str) and value.strip() else "college"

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
    # The MODEL's time to first token: measured from when the request to the
    # provider went out.
    ttft_ms: int | None = None
    # The USER's time to first token: measured from when we accepted the request.
    # Always the larger of the two, because embedding, retrieval and reranking all
    # happen before the model is called at all - on this stack that is well over a
    # second. Reporting only ttft_ms overstates how responsive the product feels.
    first_token_ms: int | None = None
    total_ms: int = 0


@dataclass
class AnswerEvent:
    type: str
    data: dict[str, Any]


@dataclass
class PipelineCapture:
    """The retrieval behind one answer, for an evaluation run.

    Evaluation needs the ranked lists WITH their chunk texts, because ground
    truth is matched by quote containment rather than by chunk id. The trace
    carries ids and scores but deliberately not texts - sending the corpus to a
    tracing vendor on every answer is not a trade worth making - so this exists
    as a separate, in-process channel.

    Not filled unless asked for, so a live chat pays nothing for it.
    """

    retrieval: RetrievalResult | None = None
    reranked: list[Candidate] = field(default_factory=list)
    context: BuiltContext | None = None
    timings: Timings | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    answer_status: str | None = None
    status_reason: str | None = None
    answer: str = ""
    citations: int = 0
    embed_cache_hit: bool | None = None

    @property
    def context_texts(self) -> list[str]:
        return [c.text for c in self.context.candidates] if self.context else []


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
    """The last `turns` user/assistant exchanges, oldest first.

    SMALLTALK IS EXCLUDED, both halves of it. "hi" is answered from the bot's
    configuration without retrieval or a model call, and the configured reply is
    a welcome that begins "Hello!" - so leaving it in history hands the model an
    example of its own assistant voice opening with a greeting, right before
    asking it not to. Measured on the demo tenant: conversations that began with
    "hi" greeted in the next answer noticeably more often than those that did not.

    It is also simply not context. Nobody's real question is clarified by
    remembering that they said hello first, and the condenser rewriting "how long
    is it?" against a greeting is strictly worse than rewriting it against the
    previous question.
    """
    rows = list(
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
    ordered = list(reversed(rows))

    keep: list[Message] = []
    for row in ordered:
        if row.role == "assistant" and row.answer_status == "smalltalk":
            # Drop the greeting, and the "hi" that prompted it: a user turn with
            # no answer after it would be read as an unanswered question.
            if keep and keep[-1].role == "user":
                keep.pop()
            continue
        keep.append(row)
    return [ChatMessage(role=row.role, content=row.content) for row in keep]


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
    trace: RequestTrace | None = None,
    persist: bool = True,
    capture: PipelineCapture | None = None,
) -> AsyncIterator[AnswerEvent]:
    """Answers one question, yielding events as it goes.

    Takes a session FACTORY, not a session: the work spans several transactions
    and a long LLM stream, and holding one open across a network call to a model
    would pin a database connection for the whole answer.

    `trace` records what each stage did. It is built here when not supplied, is a
    plain in-memory dataclass, and is exported - if the sampling rule keeps it -
    only once the answer has already reached the user. See
    app.core.observability.trace for why nothing calls a tracing SDK inline.

    `persist` is turned off by evaluation runs, which call this thousands of
    times and must not fill a customer's conversation history with test
    questions. Everything else behaves identically, so an eval measures the real
    pipeline rather than a copy of it.
    """
    settings = get_settings()
    started = time.monotonic()
    timings = Timings()
    log = logger.bind(tenant_id=str(tenant_id), bot_id=str(bot.bot_id), channel=channel)

    def snapshot(
        *,
        keyword_fallback_used: bool = False,
        gate: GateDecision | None = None,
        retrieval_query: str | None = None,
    ) -> dict[str, Any]:
        """The config behind this answer. Built per call rather than once at
        import so a config override applied for one eval run is reflected."""
        return config_snapshot(
            RuntimeFacts(
                index_version=bot.index_version,
                keyword_fallback_used=keyword_fallback_used,
                reranker_name=reranker.model_name,
                gate=gate,
                retrieval_query=retrieval_query,
            ),
            settings,
        )

    def mark_first_token() -> None:
        """Stamps the user-visible latency the first time a token goes out."""
        if timings.first_token_ms is None:
            timings.first_token_ms = int((time.monotonic() - started) * 1000)

    record = trace or build_chat_trace(
        tenant_id=tenant_id,
        bot_id=bot.bot_id,
        channel=channel,
        conversation_id=conversation_id,
        user_id=user_id,
        visitor_id=visitor_id,
        config=snapshot(),
    )

    async def send_trace() -> None:
        """Ends the trace, sends it if it is being kept, and records its id.

        The id can only be written AFTER the export, because Langfuse assigns it
        there. One extra UPDATE per traced answer, and only when tracing is on.
        """
        finalise(record)
        if not persist or not record.trace_id:
            return
        async with tenant_session(tenant_id, user_id, session_factory=session_factory) as session:
            await session.execute(
                update(Message)
                .where(Message.id == assistant_message_id)
                .values(langfuse_trace_id=record.trace_id)
            )

    async def save(**kwargs: Any) -> None:
        """Writes the turn, unless this is an eval run.

        Routed through one function so that `persist=False` cannot be honoured in
        four places and forgotten in the fifth - which would mean an eval run
        quietly writing into a customer's history.
        """
        if not persist:
            return
        with record.observe("persist"):
            await _persist(
                session_factory,
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
                user_message=user_message,
                **kwargs,
            )

    # --- conversation and the user's turn -----------------------------
    # A separate, non-optional local: the parameter stays `UUID | None` because a
    # caller may omit it, but from here on there is always a conversation, and
    # saying so holds the rest of the function to it.
    conversation: UUID
    if persist:
        async with tenant_session(tenant_id, user_id, session_factory=session_factory) as session:
            conversation = await _open_conversation(
                session,
                tenant_id=tenant_id,
                bot=bot,
                channel=channel,
                conversation_id=conversation_id,
                visitor_id=visitor_id,
            )
            history = await _load_history(session, conversation, settings.rag_history_turns)
    else:
        # An evaluation run. Opening a conversation here would write a row before
        # the persist guard is ever consulted, which is how forty test questions
        # end up in a customer's history - so the id is synthesised instead and
        # nothing is written. There is no history to load either: each eval item
        # is a standalone question by construction.
        conversation = conversation_id or uuid4()
        history = []

    # Set now rather than at build time: a new conversation has no id until the
    # row exists, and session_id is what makes a multi-turn exchange read as one
    # thread rather than as unrelated requests.
    record.session_id = str(conversation)
    record.input = user_message

    user_message_id = uuid4()
    assistant_message_id = uuid4()
    yield AnswerEvent(
        "meta",
        {
            "conversation_id": str(conversation),
            "message_id": str(assistant_message_id),
            "user_message_id": str(user_message_id),
        },
    )

    # --- smalltalk: no retrieval, no model ------------------------------
    with record.observe("smalltalk_check") as step:
        smalltalk = detect_smalltalk(user_message, bot.config)
        step.set(matched=smalltalk is not None, kind=smalltalk.kind if smalltalk else None)

    if smalltalk is not None:
        mark_first_token()
        timings.total_ms = int((time.monotonic() - started) * 1000)
        await save(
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
            config=snapshot(),
        )
        log.info(
            "answer_smalltalk",
            kind=smalltalk.kind,
            total_ms=timings.total_ms,
            first_token_ms=timings.first_token_ms,
        )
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
        if capture is not None:
            capture.answer = smalltalk.reply
            capture.answer_status = "smalltalk"
            capture.status_reason = smalltalk.kind
            capture.timings = timings
        record.output = smalltalk.reply
        record.metadata["answer_status"] = "smalltalk"
        await send_trace()
        yield AnswerEvent("done", {})
        return

    # The stages are emitted before the work, not after, so the UI shows a label
    # for the thing currently running rather than the thing just finished.
    yield AnswerEvent("status", {"stage": "searching"})

    # --- condense a follow-up ------------------------------------------
    # A generation, not a span: it is a model call, Langfuse bills and displays
    # those differently, and it is the cheapest thing to forget when wondering
    # where the tokens went.
    if history:
        with record.generation("condense") as step:
            condensed = await condense_question(
                llm, history, user_message, turns=settings.rag_history_turns
            )
            step.set(
                model=llm.model_name,
                input=user_message,
                output=condensed,
                rewritten=bool(condensed),
                history_turns=len(history),
            )
    else:
        # No history means nothing to condense against; the observation is
        # omitted rather than recorded as a no-op, so the trace shows what ran.
        condensed = None
    asked = condensed or user_message
    # Generic self-references become the institute's own name, for RETRIEVAL
    # ONLY. "where is the college" shares almost no vocabulary with "PICT is
    # located at the South part of Pune City", which is why that question was
    # refused at 0.356 similarity while its answer sat at rank 5 of the same
    # retrieval. The model still receives the student's own words.
    rewritten = rewrite_for_retrieval(
        asked,
        institute_name=bot.institute_name,
        aliases=bot.institute_aliases,
    )
    search_query = rewritten.text

    try:
        # --- embed -----------------------------------------------------
        embed_started = time.monotonic()
        with record.observe("embed_query") as step:
            query_vector, cache_hit = await _embed_query(embedder, tenant_id, search_query)
            timings.embed_ms = int((time.monotonic() - embed_started) * 1000)
            step.set(
                input=search_query,
                cache_hit=cache_hit,
                embedding_model=embedder.model_name,
                dimensions=len(query_vector),
            )

        # --- retrieve + fuse --------------------------------------------
        async with tenant_session(tenant_id, user_id, session_factory=session_factory) as session:
            retrieval = await hybrid_search(
                session,
                tenant_id=tenant_id,
                kb_id=bot.kb_id,
                index_version=bot.index_version,
                query=search_query,
                query_vector=query_vector,
                trace=record,
            )
        timings.retrieval_ms = retrieval.retrieval_ms

        yield AnswerEvent("status", {"stage": "reading"})

        # --- rerank -----------------------------------------------------
        # Only the top `rerank_depth` of the fused list is rescored. The
        # cross-encoder is ~38 ms per pair on CPU, so this slice is the dominant
        # latency knob; day 14 measures what depth actually buys.
        with record.observe("rerank") as step:
            outcome = await asyncio.to_thread(
                reranker.rerank_timed, search_query, retrieval.fused[: settings.rerank_depth]
            )
            timings.rerank_ms = outcome.rerank_ms
            reranked = outcome.candidates
            step.set(
                reranker=reranker.model_name,
                depth=min(settings.rerank_depth, len(retrieval.fused)),
                best_score=outcome.best_score,
                # The top ten, which is what a human actually reads when asking
                # why a given chunk did or did not win.
                top=[
                    {
                        "chunk_id": str(c.chunk_id),
                        "rerank_score": c.rerank_score,
                        "rrf_score": c.rrf_score,
                        "dense_rank": c.dense_rank,
                        "keyword_rank": c.keyword_rank,
                        "heading_path": c.heading_path,
                    }
                    for c in reranked[:10]
                ],
            )

        log.info(
            "answer_retrieved",
            candidates=len(retrieval.fused),
            best_rerank_score=outcome.best_score,
            embed_cache_hit=cache_hit,
            embed_ms=timings.embed_ms,
            retrieval_ms=timings.retrieval_ms,
            rerank_ms=timings.rerank_ms,
        )

        # --- the relevance gate: below it, the model is never called ------
        best = outcome.best_score
        gate = evaluate_gate(
            score_scale=reranker.score_scale,
            reranked=reranked,
            best_rerank_score=best,
            retrieval=retrieval,
            settings=settings,
            pipeline_config=bot.pipeline_config,
            query=search_query,
        )
        answerable = gate.answerable
        with record.observe("threshold") as step:
            step.set(
                decision="answer" if answerable else "no_info",
                best_score=best,
                min_score=settings.rerank_min_score,
                candidates=len(reranked),
                gate_metric=gate.metric,
                gate_value=gate.value,
                gate_threshold=gate.threshold,
                gate_zone=gate.zone,
                keyword_rescue=gate.keyword_rescue,
            )

        if capture is not None:
            capture.retrieval = retrieval
            capture.reranked = reranked
            capture.timings = timings
            capture.embed_cache_hit = cache_hit

        if not answerable:
            mark_first_token()
            timings.total_ms = int((time.monotonic() - started) * 1000)
            answer = ValidatedAnswer(
                text=bot.fallback_answer,
                answer_status="no_info",
                status_reason=gate.status_reason,
            )
            await save(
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
                status_reason=gate.status_reason,
                config=snapshot(
                    keyword_fallback_used=retrieval.keyword_fallback_used,
                    gate=gate,
                    retrieval_query=search_query if rewritten.substituted else None,
                ),
            )
            log.info(
                "answer_no_info",
                best_rerank_score=best,
                gate_metric=gate.metric,
                gate_value=gate.value,
                gate_threshold=gate.threshold,
                gate_zone=gate.zone,
                total_ms=timings.total_ms,
                first_token_ms=timings.first_token_ms,
            )
            yield AnswerEvent("token", {"text": answer.text})
            yield AnswerEvent(
                "final",
                {
                    "answer": answer.text,
                    "citations": [],
                    "answer_status": "no_info",
                    "status_reason": gate.status_reason,
                    "message_id": str(assistant_message_id),
                },
            )
            if capture is not None:
                capture.answer = answer.text
                capture.answer_status = "no_info"
                capture.status_reason = gate.status_reason
            record.output = answer.text
            record.metadata["answer_status"] = "no_info"
            await send_trace()
            yield AnswerEvent("done", {})
            return

        # --- context ------------------------------------------------------
        with record.observe("build_context") as step:
            context = build_context(reranked)
            step.set(
                output=context.text,
                tokens=context.tokens,
                sources=context.source_count,
                dropped=context.dropped,
                budget=settings.rag_max_context_tokens,
                chunk_ids=[str(c.chunk_id) for c in context.candidates],
            )
        if capture is not None:
            capture.context = context

        # --- stream the answer ----------------------------------------------
        messages = render_answer_prompt(
            bot_name=bot.name,
            institute_name=bot.institute_name,
            tone=bot.tone,
            sources=context.text,
            history=history,
            question=user_message,
        )

        yield AnswerEvent("status", {"stage": "writing"})

        result = StreamResult()
        llm_started = time.monotonic()
        streamed: list[str] = []
        # Started manually: this block yields to its consumer, who may abandon
        # it, and a context manager would record that disconnect as a failure of
        # ours rather than of the client.
        generate_step = record.start("generate", kind="generation")
        generate_step.set(input=context.text, model=llm.model_name)
        try:
            async for delta in llm.stream(messages, result=result):
                if timings.ttft_ms is None:
                    timings.ttft_ms = int((time.monotonic() - llm_started) * 1000)
                mark_first_token()
                streamed.append(delta)
                yield AnswerEvent("token", {"text": delta})
        except asyncio.CancelledError:
            # The client hung up. Record what happened and re-raise so the task
            # actually stops - the LLM stream is cancelled with it.
            timings.llm_ms = int((time.monotonic() - llm_started) * 1000)
            timings.total_ms = int((time.monotonic() - started) * 1000)
            generate_step.fail("client_disconnected", "the client closed the connection")
            generate_step.set(
                output="".join(streamed),
                usage={
                    "input_tokens": result.usage.tokens_in,
                    "output_tokens": result.usage.tokens_out,
                },
            )
            record.stop(generate_step)
            await save(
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
                config=snapshot(
                    keyword_fallback_used=retrieval.keyword_fallback_used,
                    gate=gate,
                    retrieval_query=search_query if rewritten.substituted else None,
                ),
            )
            log.info("answer_client_disconnected", total_ms=timings.total_ms)
            record.metadata["answer_status"] = "error"
            await send_trace()
            raise

        timings.llm_ms = int((time.monotonic() - llm_started) * 1000)
        raw_answer = result.text or "".join(streamed)
        generate_step.set(
            output=raw_answer,
            usage={
                "input_tokens": result.usage.tokens_in,
                "output_tokens": result.usage.tokens_out,
            },
            cost_inr=float(_cost_inr(result.usage.tokens_in, result.usage.tokens_out)),
            ttft_ms=timings.ttft_ms,
        )
        record.stop(generate_step)

        # --- validate citations ----------------------------------------------
        with record.observe("validate_citations") as step:
            answer = validate_citations(
                raw_answer,
                context.candidates,
                fallback=bot.fallback_answer,
                user_message=user_message,
            )
            step.set(
                output=answer.text,
                answer_status=answer.answer_status,
                status_reason=answer.status_reason,
                citations=len(answer.citations),
                markers_removed=answer.markers_removed,
                fallback_applied=answer.answer_status == "no_info",
                greeting_stripped=answer.greeting_stripped,
            )
        timings.total_ms = int((time.monotonic() - started) * 1000)

        await save(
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
            config=snapshot(
                keyword_fallback_used=retrieval.keyword_fallback_used,
                gate=gate,
                retrieval_query=search_query if rewritten.substituted else None,
            ),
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
            first_token_ms=timings.first_token_ms,
            llm_ms=timings.llm_ms,
            total_ms=timings.total_ms,
            embed_cache_hit=cache_hit,
            keyword_fallback_used=retrieval.keyword_fallback_used,
            gate_metric=gate.metric,
            gate_value=gate.value,
            greeting_stripped=answer.greeting_stripped,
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
        if capture is not None:
            capture.answer = answer.text
            capture.answer_status = answer.answer_status
            capture.status_reason = answer.status_reason
            capture.citations = len(answer.citations)
            capture.tokens_in = result.usage.tokens_in
            capture.tokens_out = result.usage.tokens_out
        record.output = answer.text
        record.metadata["answer_status"] = answer.answer_status
        # Sent only now, after the answer has reached the user: a slow or dead
        # Langfuse costs them nothing.
        await send_trace()
        yield AnswerEvent("done", {})

    except LLMError as exc:
        timings.total_ms = int((time.monotonic() - started) * 1000)
        friendly = "Sorry, I could not answer that just now. Please try again in a moment."
        # Marked BEFORE the row is written. save() asks whether this trace is
        # being kept in order to decide what trace id to store, and that answer
        # is cached - so a failure recorded afterwards would be too late to
        # rescue a sampled-out trace, which is exactly the case the sampling rule
        # exists for.
        step = record.observation("generate") or record.observations[-1]
        step.fail(exc.code, "the chat model call failed")
        record.metadata["answer_status"] = "error"
        if capture is not None:
            capture.answer = friendly
            capture.answer_status = "error"
            capture.status_reason = exc.code
            capture.timings = timings

        await save(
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
            config=snapshot(),
        )
        # The code, never the provider's message: that can contain a URL, a
        # request id or a fragment of the prompt.
        log.warning("answer_llm_error", code=exc.code, total_ms=timings.total_ms)
        await send_trace()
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
    config: dict[str, Any] | None = None,
) -> None:
    """Writes the turn: the question, the answer, and the retrieval behind it."""
    from datetime import UTC, datetime, timedelta

    in_context_ids = {str(c.chunk_id) for c in context.candidates}

    # Both turns are written in ONE transaction, and Postgres's now() is the
    # transaction timestamp - so without explicit stamps the question and the
    # answer share a created_at to the microsecond and "ORDER BY created_at"
    # returns them in whichever order the planner likes. That was always true;
    # it only started failing when a column was added and SQLAlchemy regrouped
    # the inserts. Stamping them from the measured timings is both deterministic
    # and honest: the question really was asked total_ms before the answer
    # existed.
    answered_at = datetime.now(UTC)
    asked_at = answered_at - timedelta(milliseconds=max(timings.total_ms, 1))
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
                created_at=asked_at,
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
                first_token_ms=timings.first_token_ms,
                config_snapshot=config or {},
                created_at=answered_at,
            )
        )
        await session.flush()

        # Every candidate that reached the context is recorded, and so are up to
        # MAX_NEAR_MISS_SOURCES that did NOT. "Why was the right chunk not used?"
        # is a more common support question than "why was this one cited?", and it
        # is unanswerable if the near misses were never written down. Capped
        # because the whole fused list is 30 rows per answer, which is a lot of
        # storage for a question nobody asks past the top few.
        in_context = [c for c in reranked if str(c.chunk_id) in in_context_ids]
        near_misses = [c for c in reranked if str(c.chunk_id) not in in_context_ids]
        recorded = in_context + near_misses[:MAX_NEAR_MISS_SOURCES]

        for position, candidate in enumerate(recorded, start=1):
            session.add(
                MessageSource(
                    tenant_id=tenant_id,
                    message_id=assistant_message_id,
                    chunk_id=candidate.chunk_id,
                    document_id=candidate.document_id,
                    title_snapshot=candidate.title,
                    url_snapshot=candidate.url,
                    heading_path_snapshot=candidate.heading_path,
                    filename_snapshot=candidate.filename,
                    text_snippet=candidate.text[:SNIPPET_CHARS],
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
            .values(last_message_at=answered_at)
        )
