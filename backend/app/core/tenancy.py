"""Tenant/user context for every RLS-protected query.

`app.tenant_id` / `app.user_id` are Postgres session settings read by the
app_current_tenant()/app_current_user() SQL functions that every RLS policy is
built on (see 0003_rls_policies). They are ALWAYS set with `set_config(..., true)`
(transaction-local) through a parameterised statement, never a plain session-level
SET and never string-formatted SQL - a session-level SET would leak the context
into whatever transaction runs next on a pooled connection; see
test_pool_leakage.py for the test that guards against this.

The app and workers only ever connect as rag_app (DATABASE_URL) - never rag_owner
(MIGRATION_DATABASE_URL, migrations only, see app.core.config.Settings).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, TypeVar
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.core.db import async_session_factory

_SET_TENANT_AND_USER = text(
    "SELECT set_config('app.tenant_id', :tenant_id, true), "
    "set_config('app.user_id', :user_id, true)"
)
_SET_USER_ONLY = text("SELECT set_config('app.user_id', :user_id, true)")

T = TypeVar("T")

SessionFactory = async_sessionmaker[AsyncSession]


def run_async_blocking(make_coroutine: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Runs an async callable to completion from synchronous code.

    Normally that is just asyncio.run. The extra case is a caller that ALREADY has
    a running event loop, where asyncio.run raises "cannot be called from a
    running event loop": the coroutine is then run on its own loop in a worker
    thread instead.

    A real Celery worker is a plain synchronous process and always takes the first
    path. The second exists because `task_always_eager` executes a task's body
    inline in whatever called it - which, in the API tests, is an async request
    handler. Rather than leave the eager path broken (and the pipeline therefore
    untestable end to end), the bridge handles both.

    `make_coroutine` is a factory, not a coroutine: a coroutine object is bound to
    nothing until awaited, but creating it on one thread and awaiting it on
    another is a trap worth not leaving open.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make_coroutine())

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(make_coroutine())).result()


@asynccontextmanager
async def tenant_session(
    tenant_id: UUID,
    user_id: UUID | None = None,
    *,
    session_factory: SessionFactory | None = None,
) -> AsyncGenerator[AsyncSession, None]:
    """Opens one transaction scoped to `tenant_id` (and optionally `user_id`).

    Commits on normal exit, rolls back on any exception (via session.begin()).
    `session_factory` overrides the process-wide one - used by the Celery bridge
    below, which needs a factory bound to the event loop the task runs on.
    """
    factory = session_factory or async_session_factory
    async with factory() as session, session.begin():
        await session.execute(
            _SET_TENANT_AND_USER,
            {"tenant_id": str(tenant_id), "user_id": str(user_id) if user_id else ""},
        )
        yield session


@asynccontextmanager
async def user_session(user_id: UUID) -> AsyncGenerator[AsyncSession, None]:
    """Opens one transaction with only app.user_id set (no tenant_id) - for
    "list my tenants" style queries, which rely on the tenants/memberships
    SELECT policies' membership branch rather than tenant scoping."""
    async with async_session_factory() as session, session.begin():
        await session.execute(_SET_USER_ONLY, {"user_id": str(user_id)})
        yield session


@asynccontextmanager
async def task_engine_session() -> AsyncGenerator[SessionFactory, None]:
    """A session factory on an engine built for THIS event loop, torn down with it.

    See run_in_tenant_session for why the process-wide engine cannot be reused
    across per-task asyncio.run() loops.

    Public because a multi-phase task (the ingestion pipeline) needs SEVERAL
    transactions on one loop: marking a job running, indexing, and marking it
    finished must not be one transaction, or a crash mid-way would roll back the
    very status that records the crash.
    """
    settings = get_settings()
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    try:
        yield async_sessionmaker(bind=engine, expire_on_commit=False, class_=AsyncSession)
    finally:
        await engine.dispose()


def run_in_tenant_session(
    tenant_id: UUID,
    work: Callable[[AsyncSession], Awaitable[T]],
    user_id: UUID | None = None,
) -> T:
    """Sync bridge for Celery tasks (which are sync) to run async work inside a
    tenant_session.

    Each call runs on its own event loop (asyncio.run) and therefore builds its
    OWN engine with NullPool, disposed before the loop closes. This is the whole
    point: an AsyncEngine's connection pool caches connections bound to the loop
    that created them, so reusing the process-wide engine (app.core.db.engine)
    across per-task asyncio.run() loops fails on the second task with
    "attached to a different loop". NullPool means nothing is cached to leak
    into the next loop.

    The cost is one connection handshake per task, which is negligible next to
    the work a background task actually does, and it keeps the worker correct
    under any Celery pool (prefork, threads, solo) without having to own an
    event loop's lifecycle.
    """

    async def _run() -> T:
        async with (
            task_engine_session() as factory,
            tenant_session(tenant_id, user_id, session_factory=factory) as session,
        ):
            return await work(session)

    return run_async_blocking(_run)


def run_in_global_session(work: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Sync bridge for Celery tasks that touch only the GLOBAL (non-RLS) tables.

    No tenant context is set, deliberately: user_sessions, email_verification_tokens
    and plans have no tenant_id and no policies, and a maintenance task that spans
    every user has no single tenant to claim. Never use this for a tenant-scoped
    table - with no `app.tenant_id` set, the policies match nothing and the query
    silently returns (or affects) zero rows.
    """

    async def _run() -> T:
        async with (
            task_engine_session() as factory,
            factory() as session,
            session.begin(),
        ):
            return await work(session)

    return run_async_blocking(_run)
