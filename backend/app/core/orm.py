"""Shared mixins for the ORM models in app/modules/*/models.py.

These mirror conventions enforced by the Alembic migrations (uuid PK default
gen_random_uuid(), created_at/updated_at timestamptz default now()) - the
`server_default`s here document that default, they do not create it; the
column defaults and the updated_at trigger both live in the migration SQL.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import TIMESTAMP, text
from sqlalchemy.orm import Mapped, mapped_column


class UUIDPKMixin:
    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=text("gen_random_uuid()")
    )


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=text("now()")
    )
