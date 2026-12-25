"""Fixtures for the RLS/tenancy test suite (tests/rls/).

Every test here runs against TEST_DATABASE_URL (rag_test), never the dev
database (DATABASE_URL / rag_platform): app.core.tenancy's and app.core.db's
session factories are monkeypatched to point at the test database for the
duration of each test in this directory. Seed data goes through the real
app code path (create_tenant_with_defaults + tenant_session), never a
superuser/owner bypass - see the module docstring in app.core.tenancy.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

import app.core.db as db_module
import app.core.tenancy as tenancy_module

# Tables to truncate between tests. `plans` is deliberately excluded - it's
# global seed/catalog data (the 'pilot' row), not per-test fixture data.
_TENANT_TABLES = (
    "chunks",
    "documents",
    "ingestion_jobs",
    "sources",
    "bots",
    "knowledge_bases",
    "subscriptions",
    "memberships",
    "tenants",
    "app_users",
)


@pytest.fixture(scope="session")
def test_database_url() -> str:
    return os.environ["TEST_DATABASE_URL"]


@pytest.fixture(scope="session")
def test_migration_database_url() -> str:
    return os.environ["TEST_MIGRATION_DATABASE_URL"]


@pytest.fixture
async def test_engine(test_database_url: str) -> AsyncGenerator[AsyncEngine, None]:
    """Function-scoped: an AsyncEngine's pool is bound to the loop that created
    it, and each test gets its own loop."""
    engine = create_async_engine(test_database_url, pool_pre_ping=True)
    yield engine
    await engine.dispose()


@pytest.fixture(autouse=True)
def _use_test_database(monkeypatch: pytest.MonkeyPatch, test_engine: AsyncEngine) -> None:
    """Points app.core.tenancy's (and app.core.db's) session factory at the test
    database for this test only, so tenant_session/user_session - the real app
    code path - run against rag_test instead of the dev database."""
    test_session_factory = async_sessionmaker(
        bind=test_engine, expire_on_commit=False, class_=AsyncSession
    )
    monkeypatch.setattr(tenancy_module, "async_session_factory", test_session_factory)
    monkeypatch.setattr(db_module, "async_session_factory", test_session_factory)


@pytest.fixture(autouse=True)
async def _clean_tenant_tables(
    test_migration_database_url: str,
) -> AsyncGenerator[None, None]:
    """Truncates every tenant-owned table after each test, as rag_owner (the only
    role with BYPASSRLS, so this is the only connection allowed to see/clear every
    tenant's rows at once - a real test never uses it to read or seed data)."""
    yield
    engine = create_async_engine(test_migration_database_url)
    try:
        async with engine.begin() as conn:
            tables = ", ".join(_TENANT_TABLES)
            await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()
