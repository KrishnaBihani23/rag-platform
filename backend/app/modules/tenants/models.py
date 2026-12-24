"""Tenant is the root of tenant scoping: every other tenant-owned table's
tenant_id FK points at tenants.id (tenants itself has no tenant_id column).
Membership links an app_user to a tenant. Bot is a tenant's deployable widget."""

from __future__ import annotations

import uuid

from sqlalchemy import ForeignKey, ForeignKeyConstraint, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class Tenant(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "tenants"

    name: Mapped[str]
    slug: Mapped[str]
    vertical: Mapped[str]
    status: Mapped[str]


class Membership(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "memberships"

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app_users.id"))
    role: Mapped[str]


class Bot(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "bots"
    __table_args__ = (
        ForeignKeyConstraint(
            ["kb_id", "tenant_id"], ["knowledge_bases.id", "knowledge_bases.tenant_id"]
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    kb_id: Mapped[uuid.UUID]
    name: Mapped[str]
    site_key: Mapped[str]
    allowed_domains: Mapped[list[str]] = mapped_column(ARRAY(Text))
    config: Mapped[dict[str, object]] = mapped_column(JSONB)
    status: Mapped[str]
