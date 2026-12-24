"""Tenant/user context for every RLS-protected query.

`app.tenant_id` / `app.user_id` are Postgres session settings read by the
app_current_tenant()/app_current_user() SQL functions that every RLS policy is
built on (see 0003_rls_policies). They are ALWAYS set with `set_config(..., true)`
(transaction-local) through a parameterised statement, never a plain session-level
SET and never string-formatted SQL - a session-level SET would leak the context
into whatever transaction runs next on a pooled connection; see
test_no_leakage_across_pooled_connection for the test that guards against this.

The app and workers only ever connect as rag_app (DATABASE_URL) - never rag_owner
(MIGRATION_DATABASE_URL, migrations only, see app.core.config.Settings).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TypeVar
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import async_session_factory

_SET_TENANT_AND_USER = text(
    "SELECT set_config('app.tenant_id', :tenant_id, true), "
    "set_config('app.user_id', :user_id, true)"
)
_SET_USER_ONLY = text("SELECT set_config('app.user_id', :user_id, true)")

T = TypeVar("T")


@asynccontextmanager
async def tenant_session(
    tenant_id: UUID, user_id: UUID | None = None
) -> AsyncGenerator[AsyncSession, None]:
    """Opens one transaction scoped to `tenant_id` (and optionally `user_id`).

    Commits on normal exit, rolls back on any exception (via session.begin()).
    """
    async with async_session_factory() as session, session.begin():
        await session.execute(
            _SET_TENANT_AND_USER,
            {"tenant_id": str(tenant_id), "user_id": str(user_id) if user_id else ""},
        )
        yield session


@asynccontextmanager
async def user_session(user_id: UUID) -> AsyncGenerator[AsyncSession, None]:
    """Opens one transaction with only app.user_id set (no tenant_id) - for
    "list my tenants" style queries, which rely on the tenants/memberships
    policies' membership-based USING clause rather than tenant scoping."""
    async with async_session_factory() as session, session.begin():
        await session.execute(_SET_USER_ONLY, {"user_id": str(user_id)})
        yield session


def run_in_tenant_session(
    tenant_id: UUID,
    work: Callable[[AsyncSession], Awaitable[T]],
    user_id: UUID | None = None,
) -> T:
    """Sync bridge for Celery tasks (which are sync) to run async work inside a
    tenant_session. Each call opens its own event loop and connection, matching a
    Celery task's typical one-task-one-DB-round-trip shape."""

    async def _run() -> T:
        async with tenant_session(tenant_id, user_id) as session:
            return await work(session)

    return asyncio.run(_run())
