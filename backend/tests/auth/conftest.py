"""Fixtures for the auth/API test suite.

Like tests/rls, everything here runs against TEST_DATABASE_URL (rag_test), never
the dev database: both app.core.db's and app.core.tenancy's session factories are
repointed for the duration of each test, which covers every auth query too (see
app.modules.auth.sessions.global_session_factory).

Requests go through the real ASGI app, so they traverse the real middleware
stack - including the Origin/CSRF check, which is why every state-changing
request here sends an Origin header.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

import app.core.db as db_module
import app.core.tenancy as tenancy_module
from app.core import redis as redis_module
from app.core.config import get_settings
from app.main import app

_TABLES = (
    "chunks",
    "documents",
    "ingestion_jobs",
    "sources",
    "bots",
    "knowledge_bases",
    "subscriptions",
    "memberships",
    "email_verification_tokens",
    "user_sessions",
    "tenants",
    "app_users",
)


@pytest.fixture(scope="session")
def dashboard_origin() -> str:
    return get_settings().dashboard_origin


@pytest.fixture
async def auth_engine() -> AsyncGenerator[AsyncEngine, None]:
    """Function-scoped: an AsyncEngine's pool is bound to the loop that created
    it, and each test gets its own loop."""
    engine = create_async_engine(os.environ["TEST_DATABASE_URL"], pool_pre_ping=True)
    yield engine
    await engine.dispose()


@pytest.fixture(autouse=True)
def _use_test_database(monkeypatch: pytest.MonkeyPatch, auth_engine: AsyncEngine) -> None:
    factory = async_sessionmaker(bind=auth_engine, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr(tenancy_module, "async_session_factory", factory)
    monkeypatch.setattr(db_module, "async_session_factory", factory)


@pytest.fixture(autouse=True)
async def _clean_tables() -> AsyncGenerator[None, None]:
    yield
    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.begin() as conn:
            tables = ", ".join(_TABLES)
            await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()


@pytest.fixture(autouse=True)
async def _isolated_redis(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[None, None]:
    """A Redis client bound to THIS test's event loop, flushed afterwards.

    Two reasons: a redis-py connection pool is tied to the loop that created it,
    and pytest-asyncio gives each test a fresh loop; and login throttling lives in
    Redis rather than in a table, so TRUNCATE would not reset it between tests.
    """
    client = Redis.from_url(get_settings().redis_url, decode_responses=True)
    monkeypatch.setattr(redis_module, "redis_client", client)
    try:
        yield
    finally:
        keys = await client.keys("ratelimit:*")
        if keys:
            await client.delete(*keys)
        await client.aclose()


@pytest.fixture
async def api() -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


@pytest.fixture
def origin_headers(dashboard_origin: str) -> dict[str, str]:
    return {"Origin": dashboard_origin}


@pytest.fixture
async def tenant_b() -> Any:
    """A second tenant created straight through the service layer, with no
    relationship to whichever user the test logs in as. Nothing in the test ever
    authenticates as tenant B - its ids exist only to be rejected."""
    from app.modules.tenants.services import create_tenant_with_defaults

    return await create_tenant_with_defaults(
        name="Institute B", owner_email="tenant-b-owner@example.com"
    )


@pytest.fixture
async def tenant_b_id(tenant_b: Any) -> str:
    return str(tenant_b.tenant_id)


@pytest.fixture
async def tenant_b_bot_id(tenant_b: Any) -> str:
    return str(tenant_b.bot_id)
