"""Fixtures for the crawler suite.

CRAWLER_ALLOW_PRIVATE_HOSTS is true here, and only here, so the tests can crawl a
server on 127.0.0.1. test_ssrf.py overrides it back to false, because the rules it
checks are the production ones.
"""

from __future__ import annotations

import os
import socket
from collections.abc import AsyncGenerator, Generator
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
from app.workers.celery_app import celery_app
from tests.crawler.site import LocalSite

_TABLES = (
    "crawl_pages",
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


@pytest.fixture(autouse=True)
def _crawler_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> Generator[None, None, None]:
    monkeypatch.setenv("ENV", "test")
    # Tracing OFF by default for every test. Without this the suite ships real
    # traces to Langfuse Cloud - the evaluation tests did exactly that once, and
    # a test run that calls a third-party service is a test run that can fail
    # because someone else's service is down, and that quietly spends the
    # project's trace quota. The tests that DO exercise tracing install a
    # MemoryExporter and turn it back on themselves.
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    # Automatic recalibration OFF. It generates fifteen questions with the
    # model and runs a retrieval for each, which turns every crawl or upload
    # test into minutes of work and a provider call it has no business making.
    # The calibration rules are tested directly in tests/rag/test_gate_zones.py.
    monkeypatch.setenv("CALIBRATION_AUTO_ENABLED", "false")
    # Neutralised so a developer's local allowlist (demo-site, for the demo
    # crawl) cannot change what these tests consider private.
    monkeypatch.setenv("CRAWLER_PRIVATE_HOST_ALLOWLIST", "")
    monkeypatch.setenv("CRAWLER_ALLOW_PRIVATE_HOSTS", "true")
    # The test site is on an ephemeral port, which is not 80 or 443.
    monkeypatch.setenv("CRAWLER_ALLOWED_PORTS", "80,443,1024-65535")
    monkeypatch.setenv("CRAWLER_MIN_DELAY_SECONDS", "0")
    monkeypatch.setenv("EMBEDDER", "fake")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    # Playwright is a separate, slow test; the rest of the suite must not reach
    # for a browser that is not in this image.
    monkeypatch.setenv("CRAWLER_BROWSER_ENABLED", "false")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.fixture
def site() -> Generator[LocalSite, None, None]:
    server = LocalSite()
    server.start()
    # The address a sibling container can reach us on.
    try:
        server.host_ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        server.host_ip = "127.0.0.1"
    try:
        yield server
    finally:
        server.stop()


# --- database fixtures, opt-in via @pytest.mark.db --------------------------
#
# Most of this suite touches no database at all: the SSRF rules, URL
# normalisation, robots parsing, sitemap parsing and the browser screening are
# all pure logic or plain HTTP. Building an engine, a Redis client and running a
# TRUNCATE for each of those ~110 tests was pure cost - and it also meant the
# Playwright CI job, which needs no database, could not run without one.
#
# So the database fixtures are requested by marker. A module that forgets the
# marker does not silently fall through to the dev database: without the repoint
# it uses DATABASE_URL, which in the browser job is deliberately unreachable and
# in local runs is already the test database.


def _wants_database(request: pytest.FixtureRequest) -> bool:
    return request.node.get_closest_marker("db") is not None


@pytest.fixture
async def crawler_engine(
    request: pytest.FixtureRequest,
) -> AsyncGenerator[AsyncEngine | None, None]:
    """The test-database engine, or None for a test that does not want one.

    Returning None rather than being requested conditionally: an async fixture
    cannot be pulled in on demand with getfixturevalue (pytest-asyncio has to
    resolve it), so the decision is made inside.
    """
    if not _wants_database(request):
        yield None
        return
    engine = create_async_engine(os.environ["TEST_DATABASE_URL"], pool_pre_ping=True)
    yield engine
    await engine.dispose()


@pytest.fixture(autouse=True)
def _use_test_database(monkeypatch: pytest.MonkeyPatch, crawler_engine: AsyncEngine | None) -> None:
    if crawler_engine is None:
        return
    factory = async_sessionmaker(bind=crawler_engine, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr(tenancy_module, "async_session_factory", factory)
    monkeypatch.setattr(db_module, "async_session_factory", factory)


@pytest.fixture(autouse=True)
async def _clean_tables(request: pytest.FixtureRequest) -> AsyncGenerator[None, None]:
    yield
    if not _wants_database(request):
        return
    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.begin() as conn:
            await conn.execute(text(f"TRUNCATE {', '.join(_TABLES)} RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()


@pytest.fixture(autouse=True)
async def _isolated_redis(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[None, None]:
    if not _wants_database(request):
        yield
        return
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
def eager_celery() -> Generator[None, None, None]:
    previous_eager = celery_app.conf.task_always_eager
    previous_propagate = celery_app.conf.task_eager_propagates
    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True
    try:
        yield
    finally:
        celery_app.conf.task_always_eager = previous_eager
        celery_app.conf.task_eager_propagates = previous_propagate


@pytest.fixture
async def api() -> AsyncGenerator[AsyncClient, None]:
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


@pytest.fixture
def origin_headers() -> dict[str, str]:
    return {"Origin": get_settings().dashboard_origin}


@pytest.fixture
async def owner(api: AsyncClient, origin_headers: dict[str, str]) -> dict[str, Any]:
    from tests.ingestion.helpers import signup_owner

    return await signup_owner(api, origin_headers, email="crawl-owner@example.com")


@pytest.fixture
async def kb_id(owner: dict[str, Any]) -> str:
    return str(owner["kb_id"])
