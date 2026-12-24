"""GLOBAL table (no tenant_id): a user can belong to many tenants via memberships."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class AppUser(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "app_users"

    email: Mapped[str]
    password_hash: Mapped[str | None]
    email_verified_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
