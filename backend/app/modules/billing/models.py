"""Plan is a GLOBAL table (no tenant_id): shared catalog data. Subscription is the
one row per tenant that points at it."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import TIMESTAMP, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class Plan(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "plans"

    code: Mapped[str]
    name: Mapped[str]
    limits: Mapped[dict[str, object]] = mapped_column(JSONB)


class Subscription(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "subscriptions"

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    plan_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("plans.id"))
    status: Mapped[str]
    current_period_start: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    current_period_end: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
