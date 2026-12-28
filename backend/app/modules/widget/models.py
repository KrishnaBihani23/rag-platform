"""Leads and install events.

A lead is the product's actual output. An institute's chatbot that answers
questions beautifully and captures no enquiries has cost them money, so this is
the table the rest of the widget exists to fill.

`consent_text` is stored verbatim rather than as a reference to the bot's
settings, because consent is a claim about what a specific person was shown at a
specific moment. If the settings are edited six months later, every past lead
would otherwise appear to have agreed to the new wording - which is not true, and
is the sort of thing that matters precisely when someone disputes it.

conversation_id carries no foreign key: a lead must outlive the conversation it
came from, including one removed for retention.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import TIMESTAMP, ForeignKey, ForeignKeyConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class Lead(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "leads"
    __table_args__ = (
        ForeignKeyConstraint(
            ["bot_id", "tenant_id"], ["bots.id", "bots.tenant_id"], ondelete="CASCADE"
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    bot_id: Mapped[uuid.UUID]
    conversation_id: Mapped[uuid.UUID | None]
    name: Mapped[str]
    phone: Mapped[str]
    email: Mapped[str | None]
    course_interest: Mapped[str | None]
    page_url: Mapped[str | None]
    consent_text: Mapped[str]
    consent_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    # Salted hash. The raw address is never stored - it is only ever needed to
    # spot abuse, never to identify anybody.
    ip_hash: Mapped[str | None]
    user_agent: Mapped[str | None]


class WidgetSessionEvent(UUIDPKMixin, TimestampMixin, Base):
    """One row per origin per hour, for the "Check installation" indicator."""

    __tablename__ = "widget_session_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["bot_id", "tenant_id"], ["bots.id", "bots.tenant_id"], ondelete="CASCADE"
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    bot_id: Mapped[uuid.UUID]
    origin: Mapped[str]
