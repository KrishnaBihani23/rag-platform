"""Conversation history: what the bot was asked, what it said, and why.

`messages` is wide because the first question anyone asks of a RAG system in
production is "why did it answer that, and what did it cost?". Keeping the
timings, token counts and status on the row makes that answerable without
reconstructing anything from logs - and the logs deliberately contain no message
text, so there would be nothing to reconstruct from.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import TIMESTAMP, ForeignKey, ForeignKeyConstraint, Numeric
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class Conversation(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "conversations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["bot_id", "tenant_id"], ["bots.id", "bots.tenant_id"], ondelete="CASCADE"
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    bot_id: Mapped[uuid.UUID]
    channel: Mapped[str]
    visitor_id: Mapped[str | None]
    started_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    last_message_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))


class Message(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "messages"
    __table_args__ = (
        ForeignKeyConstraint(
            ["conversation_id", "tenant_id"],
            ["conversations.id", "conversations.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    conversation_id: Mapped[uuid.UUID]
    role: Mapped[str]
    content: Mapped[str]
    # The standalone rewrite of a follow-up ("can I pay in instalments?" ->
    # "can I pay the Full Stack Java fee in instalments?"). Null when there was no
    # history to condense against.
    condensed_query: Mapped[str | None]
    answer_status: Mapped[str | None]
    status_reason: Mapped[str | None]
    model: Mapped[str | None]
    prompt_version: Mapped[str | None]
    tokens_in: Mapped[int | None]
    tokens_out: Mapped[int | None]
    cost_inr: Mapped[Decimal | None] = mapped_column(Numeric(12, 6))
    # The model's own time to first token.
    ttft_ms: Mapped[int | None]
    # Request received -> first token sent to the client. Always >= ttft_ms,
    # because it includes embedding, retrieval and reranking as well. This is the
    # number a user would recognise as "how long before it started answering".
    first_token_ms: Mapped[int | None]
    total_ms: Mapped[int | None]
    embed_ms: Mapped[int | None]
    retrieval_ms: Mapped[int | None]
    rerank_ms: Mapped[int | None]
    llm_ms: Mapped[int | None]
    embed_cache_hit: Mapped[bool | None]
    langfuse_trace_id: Mapped[str | None]
    feedback: Mapped[str | None]
    # A visitor's own words about why an answer was unhelpful. Stored here, in
    # the tenant-isolated database, and never logged.
    feedback_comment: Mapped[str | None]
    feedback_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    # The knobs that produced this answer, so it can be re-judged later against a
    # config that has since changed. See generation.snapshot.config_snapshot.
    # default= (not server_default) so the ORM omits the column rather than
    # sending an explicit NULL into a NOT NULL column - the same bug class that
    # bit crawl_config and ingestion_jobs.cancel_requested.
    config_snapshot: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict)


class MessageSource(UUIDPKMixin, TimestampMixin, Base):
    """One retrieved chunk behind one answer.

    chunk_id and document_id carry no foreign key deliberately: a customer
    deleting a document must not break the record of what the bot already told
    someone, so the title and URL are snapshotted here instead.
    """

    __tablename__ = "message_sources"
    __table_args__ = (
        ForeignKeyConstraint(
            ["message_id", "tenant_id"],
            ["messages.id", "messages.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    message_id: Mapped[uuid.UUID]
    chunk_id: Mapped[uuid.UUID]
    document_id: Mapped[uuid.UUID | None]
    title_snapshot: Mapped[str | None]
    url_snapshot: Mapped[str | None]
    heading_path_snapshot: Mapped[str | None]
    filename_snapshot: Mapped[str | None]
    # A short extract, so a human reading the retrieval record can see what the
    # chunk actually said without looking it up - and can still see it after the
    # chunk has been re-indexed away.
    text_snippet: Mapped[str | None]
    rank: Mapped[int]
    dense_score: Mapped[float | None]
    keyword_score: Mapped[float | None]
    rerank_score: Mapped[float | None]
    in_context: Mapped[bool] = mapped_column(default=False)
    cited: Mapped[bool] = mapped_column(default=False)
