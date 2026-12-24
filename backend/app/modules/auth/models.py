"""GLOBAL tables (no tenant_id, no RLS): a user can belong to many tenants via
memberships, and a session belongs to a user rather than a tenant."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import TIMESTAMP, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class AppUser(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "app_users"

    email: Mapped[str]
    full_name: Mapped[str | None]
    password_hash: Mapped[str | None]
    email_verified_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class UserSession(UUIDPKMixin, TimestampMixin, Base):
    """One row per login. `token_hash` is sha256 of the cookie value; the raw
    token is never stored, so this table cannot be replayed as a credential."""

    __tablename__ = "user_sessions"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app_users.id", ondelete="CASCADE"))
    token_hash: Mapped[str]
    active_tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("tenants.id", ondelete="SET NULL")
    )
    last_seen_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    ip: Mapped[str | None]
    user_agent: Mapped[str | None]
    revoked_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class EmailVerificationToken(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "email_verification_tokens"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app_users.id", ondelete="CASCADE"))
    token_hash: Mapped[str]
    expires_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
