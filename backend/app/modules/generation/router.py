"""The playground: ask the bot a question and watch it answer.

The chat endpoint is Server-Sent Events rather than a WebSocket because the data
flows one way and SSE survives proxies, reconnects and the browser's own
EventSource with no protocol of our own. The generator in pipeline.py does the
work; this module only turns its events into `data:` frames.

CLIENT DISCONNECT matters more than it sounds. A user who closes the tab
mid-answer leaves a model call running, and an LLM call we no longer have a reader
for is money spent on nothing. Starlette raises CancelledError into the generator
when the connection drops, the pipeline records `client_disconnected`, and the
stream stops.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.core.tenancy import tenant_session
from app.modules.auth.deps import Principal, TenantDb, TenantPrincipal, require_role
from app.modules.auth.ratelimit import (
    MAX_PLAYGROUND_MESSAGES_PER_MINUTE,
    check_playground_allowed,
    record_playground_message,
)
from app.modules.generation.models import Conversation, Message, MessageSource
from app.modules.generation.pipeline import BotContext, answer_question
from app.modules.ingestion.embedding import get_embedder
from app.modules.ingestion.models import KnowledgeBase
from app.modules.retrieval.rerank import get_reranker
from app.modules.tenants.models import Bot, Tenant

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["playground"])

DEBUG_ROLES = ("owner", "admin")
DebugPrincipal = Annotated[Principal, Depends(require_role(*DEBUG_ROLES))]

# Long enough for a real question, short enough that nobody pastes a document in.
MAX_MESSAGE_CHARS = 1000


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: UUID | None = None


class CitationResponse(BaseModel):
    n: int
    document_id: str | None
    title: str | None
    url: str | None
    filename: str | None
    page_start: int | None
    heading_path: str | None
    snippet: str


class MessageResponse(BaseModel):
    id: UUID
    role: str
    content: str
    condensed_query: str | None
    answer_status: str | None
    status_reason: str | None
    model: str | None
    prompt_version: str | None
    tokens_in: int | None
    tokens_out: int | None
    cost_inr: float | None
    ttft_ms: int | None
    total_ms: int | None
    embed_ms: int | None
    retrieval_ms: int | None
    rerank_ms: int | None
    llm_ms: int | None
    embed_cache_hit: bool | None
    first_token_ms: int | None
    config_snapshot: dict[str, Any] = {}
    created_at: datetime
    citations: list[CitationResponse] = []
    sources: list[dict[str, Any]] = []


class ConversationSummary(BaseModel):
    id: UUID
    bot_id: UUID
    channel: str
    started_at: datetime
    last_message_at: datetime
    message_count: int
    preview: str | None


class ConversationDetail(BaseModel):
    id: UUID
    bot_id: UUID
    channel: str
    started_at: datetime
    last_message_at: datetime
    messages: list[MessageResponse]


async def _require_bot(db: AsyncSession, bot_id: UUID) -> Bot:
    """The bot, or 404. Another tenant's id is invisible, not forbidden."""
    bot = await db.scalar(select(Bot).where(Bot.id == bot_id))
    if bot is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Bot not found.")
    return bot


async def _bot_context(db: AsyncSession, bot: Bot) -> BotContext:
    knowledge_base = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == bot.kb_id))
    tenant = await db.scalar(select(Tenant).where(Tenant.id == bot.tenant_id))
    return BotContext(
        bot_id=bot.id,
        kb_id=bot.kb_id,
        name=bot.name,
        institute_name=tenant.name if tenant else bot.name,
        index_version=knowledge_base.active_index_version if knowledge_base else 1,
        config=dict(bot.config or {}),
        pipeline_config=dict(knowledge_base.pipeline_config or {}) if knowledge_base else {},
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    """One SSE frame. The event name goes on its own line so EventSource can
    dispatch by type rather than every consumer sniffing the payload."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/bots/{bot_id}/playground/chat")
async def playground_chat(
    bot_id: UUID,
    payload: ChatRequest,
    request: Request,
    principal: TenantPrincipal,
) -> StreamingResponse:
    """Streams an answer. Any member role may use the playground."""
    assert principal.tenant_id is not None
    tenant_id = principal.tenant_id

    message = payload.message.strip()
    if not message:
        raise AppError(status.HTTP_400_BAD_REQUEST, "empty_message", "Please type a question.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise AppError(
            status.HTTP_400_BAD_REQUEST,
            "message_too_long",
            f"Please keep your question under {MAX_MESSAGE_CHARS} characters.",
            {"max_chars": MAX_MESSAGE_CHARS},
        )

    # Throttled before any work and before the stream opens, so the refusal is a
    # real 429 in the standard error shape rather than an error event inside a 200.
    if principal.user_id is not None:
        decision = await check_playground_allowed(str(principal.user_id))
        if not decision.allowed:
            raise AppError(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "rate_limited",
                "You are sending messages too quickly. Please wait a moment.",
                {
                    "limit_per_minute": MAX_PLAYGROUND_MESSAGES_PER_MINUTE,
                    "retry_after_seconds": 60,
                },
            )
        await record_playground_message(str(principal.user_id))

    # The bot is resolved BEFORE the response starts: a 404 must be a 404, not an
    # error event inside a 200 stream.
    async with tenant_session(tenant_id, principal.user_id) as session:
        bot = await _require_bot(session, bot_id)
        bot_context = await _bot_context(session, bot)

    from app.core.db import async_session_factory
    from app.modules.generation.llm import get_llm

    embedder = get_embedder()
    reranker = get_reranker()
    llm = get_llm()

    async def event_stream() -> Any:
        try:
            async for event in answer_question(
                async_session_factory,
                tenant_id=tenant_id,
                user_id=principal.user_id,
                bot=bot_context,
                user_message=message,
                channel="playground",
                conversation_id=payload.conversation_id,
                embedder=embedder,
                reranker=reranker,
                llm=llm,
            ):
                yield _sse(event.type, event.data)
        except asyncio.CancelledError:
            # The pipeline has already recorded client_disconnected; nothing can
            # be sent on a closed connection, so just stop.
            logger.info(
                "playground_client_disconnected",
                tenant_id=str(tenant_id),
                bot_id=str(bot_id),
            )
            raise
        except Exception:  # noqa: BLE001 - the stream must always terminate
            logger.exception(
                "playground_stream_failed", tenant_id=str(tenant_id), bot_id=str(bot_id)
            )
            yield _sse(
                "error",
                {
                    "code": "internal_error",
                    "message": "Something went wrong. Please try again.",
                },
            )
            yield _sse("done", {})

    del request  # Starlette cancels the generator on disconnect; no polling needed.

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            # Without this, nginx buffers the whole stream and the user sees
            # nothing until the answer is complete - which defeats streaming.
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/bots/{bot_id}/conversations")
async def list_conversations(
    bot_id: UUID,
    db: TenantDb,
    channel: Annotated[str, Query()] = "playground",
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> list[ConversationSummary]:
    await _require_bot(db, bot_id)

    rows = (
        (
            await db.execute(
                select(Conversation)
                .where(Conversation.bot_id == bot_id, Conversation.channel == channel)
                .order_by(Conversation.last_message_at.desc())
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )

    summaries = []
    for conversation in rows:
        messages = (
            (
                await db.execute(
                    select(Message)
                    .where(Message.conversation_id == conversation.id)
                    .order_by(Message.created_at)
                )
            )
            .scalars()
            .all()
        )
        first_user = next((m for m in messages if m.role == "user"), None)
        summaries.append(
            ConversationSummary(
                id=conversation.id,
                bot_id=conversation.bot_id,
                channel=conversation.channel,
                started_at=conversation.started_at,
                last_message_at=conversation.last_message_at,
                message_count=len(messages),
                preview=(first_user.content[:80] if first_user else None),
            )
        )
    return summaries


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: UUID, db: TenantDb) -> ConversationDetail:
    conversation = await db.scalar(select(Conversation).where(Conversation.id == conversation_id))
    if conversation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

    messages = (
        (
            await db.execute(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at)
            )
        )
        .scalars()
        .all()
    )

    responses = []
    for message in messages:
        sources = (
            (
                await db.execute(
                    select(MessageSource)
                    .where(MessageSource.message_id == message.id)
                    .order_by(MessageSource.rank)
                )
            )
            .scalars()
            .all()
        )
        # Rebuilt from the snapshots on the row, not from a join: the chunk may
        # have been re-indexed or its document deleted since, and the history has
        # to render either way.
        citations = [
            CitationResponse(
                n=index,
                document_id=str(source.document_id) if source.document_id else None,
                title=source.title_snapshot,
                url=source.url_snapshot,
                filename=source.filename_snapshot,
                page_start=None,
                heading_path=source.heading_path_snapshot,
                snippet=source.text_snippet or "",
            )
            for index, source in enumerate([s for s in sources if s.cited], start=1)
        ]
        responses.append(
            MessageResponse(
                id=message.id,
                role=message.role,
                content=message.content,
                condensed_query=message.condensed_query,
                answer_status=message.answer_status,
                status_reason=message.status_reason,
                model=message.model,
                prompt_version=message.prompt_version,
                tokens_in=message.tokens_in,
                tokens_out=message.tokens_out,
                cost_inr=float(message.cost_inr) if message.cost_inr is not None else None,
                ttft_ms=message.ttft_ms,
                total_ms=message.total_ms,
                embed_ms=message.embed_ms,
                retrieval_ms=message.retrieval_ms,
                rerank_ms=message.rerank_ms,
                llm_ms=message.llm_ms,
                embed_cache_hit=message.embed_cache_hit,
                first_token_ms=message.first_token_ms,
                config_snapshot=dict(message.config_snapshot or {}),
                created_at=message.created_at,
                citations=citations,
                sources=[
                    {
                        "chunk_id": str(source.chunk_id),
                        "document_id": str(source.document_id) if source.document_id else None,
                        "title": source.title_snapshot,
                        "url": source.url_snapshot,
                        "heading_path": source.heading_path_snapshot,
                        "filename": source.filename_snapshot,
                        "snippet": source.text_snippet,
                        "rank": source.rank,
                        "dense_score": source.dense_score,
                        "keyword_score": source.keyword_score,
                        "rerank_score": source.rerank_score,
                        "in_context": source.in_context,
                        "cited": source.cited,
                    }
                    for source in sources
                ],
            )
        )

    return ConversationDetail(
        id=conversation.id,
        bot_id=conversation.bot_id,
        channel=conversation.channel,
        started_at=conversation.started_at,
        last_message_at=conversation.last_message_at,
        messages=responses,
    )
