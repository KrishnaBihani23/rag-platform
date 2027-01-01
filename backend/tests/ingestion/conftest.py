"""Fixtures for the ingestion suite.

Everything runs against rag_test and against a per-test upload directory, so no
test can read, write or delete another test's files - or the dev stack's.

The embedder is forced to `fake` for the whole suite. That is a hard requirement,
not a convenience: a test that reaches the real provider costs money, needs
network, and would fail in CI where no key exists. The ONE test allowed to use a
real key is marked `live` and excluded by default (see pyproject's addopts).
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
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
from app.workers.celery_app import celery_app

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
def origin_headers(dashboard_origin: str) -> dict[str, str]:
    return {"Origin": dashboard_origin}


@pytest.fixture
async def ingestion_engine() -> AsyncGenerator[AsyncEngine, None]:
    """Function-scoped on purpose. An AsyncEngine's pool caches connections bound
    to the loop that opened them, and pytest-asyncio gives each test its own loop
    (asyncio_default_fixture_loop_scope = "function"), so a session-scoped engine
    would hand later tests connections belonging to a closed loop."""
    engine = create_async_engine(os.environ["TEST_DATABASE_URL"], pool_pre_ping=True)
    yield engine
    await engine.dispose()


@pytest.fixture(autouse=True)
def _use_test_database(monkeypatch: pytest.MonkeyPatch, ingestion_engine: AsyncEngine) -> None:
    factory = async_sessionmaker(bind=ingestion_engine, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr(tenancy_module, "async_session_factory", factory)
    monkeypatch.setattr(db_module, "async_session_factory", factory)


@pytest.fixture(autouse=True)
def _isolated_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Generator[None, None, None]:
    """Per-test UPLOAD_DIR and a fake embedder, with the settings cache cleared.

    get_settings is lru_cached, so changing the environment is not enough on its
    own - the cache has to be dropped both before and after, or one test's
    settings leak into the next.
    """
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EMBEDDER", "fake")
    # Automatic recalibration OFF. It generates fifteen questions with the
    # model and runs a retrieval for each, which turns every crawl or upload
    # test into minutes of work and a provider call it has no business making.
    # The calibration rules are tested directly in tests/rag/test_gate_zones.py.
    monkeypatch.setenv("CALIBRATION_AUTO_ENABLED", "false")
    # The Celery tasks build their OWN engine from settings.database_url (they run
    # on their own event loop, so they cannot share the process-wide one), which
    # means repointing the session factories is not enough - without this, an
    # eagerly-executed task would read and write the DEV database while the test
    # asserts against rag_test, and every document would look stuck on "pending".
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.fixture(autouse=True)
async def _clean_tables() -> AsyncGenerator[None, None]:
    yield
    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.begin() as conn:
            await conn.execute(text(f"TRUNCATE {', '.join(_TABLES)} RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()


@pytest.fixture(autouse=True)
async def _isolated_redis(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[None, None]:
    """A Redis client bound to THIS test's loop; see tests/auth/conftest.py."""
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
def eager_celery() -> Generator[None, None, None]:
    """Runs tasks in-process, synchronously, for pipeline tests.

    Restored afterwards: task_always_eager is global process state, and leaving it
    on silently turns the real-worker integration test into another eager test.
    """
    previous_eager = celery_app.conf.task_always_eager
    previous_propagate = celery_app.conf.task_eager_propagates
    celery_app.conf.task_always_eager = True
    # Propagate so a bug inside a task surfaces as a test failure rather than a
    # silently swallowed result.
    celery_app.conf.task_eager_propagates = True
    try:
        yield
    finally:
        celery_app.conf.task_always_eager = previous_eager
        celery_app.conf.task_eager_propagates = previous_propagate


@pytest.fixture
async def owner(api: AsyncClient, origin_headers: dict[str, str]) -> dict[str, Any]:
    """A signed-in owner with a default knowledge base. `api` holds their cookie."""
    from tests.ingestion.helpers import signup_owner

    return await signup_owner(api, origin_headers)


@pytest.fixture
async def kb_id(owner: dict[str, Any]) -> str:
    return str(owner["kb_id"])
