"""Fixtures for the RAG suite.

Database fixtures are opt-in via @pytest.mark.db, as in tests/crawler: half of
this suite is pure logic (RRF arithmetic, citation validation, smalltalk) and
building an engine for those is pure cost.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, Generator
from typing import Any
from uuid import UUID, uuid4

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
from app.modules.generation.pipeline import BotContext
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.retrieval.hybrid import Candidate

# Captured at IMPORT time, before _rag_settings repoints DATABASE_URL at the test
# database. The live tests need the dev database, which is where `make demo-load`
# put the demo knowledge base.
APP_DATABASE_URL = os.environ.get("DATABASE_URL", "")

_TABLES = (
    # Children before parents: these are truncated in order.
    "leads",
    "widget_session_events",
    "eval_results",
    "eval_runs",
    "eval_items",
    "eval_datasets",
    "message_sources",
    "messages",
    "conversations",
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


def _wants_database(request: pytest.FixtureRequest) -> bool:
    return request.node.get_closest_marker("db") is not None


@pytest.fixture(autouse=True)
def _rag_settings(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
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
    monkeypatch.setenv("EMBEDDER", "fake")
    # Never a real model in the default suite: FakeLLM is injected explicitly, and
    # this makes an accidental real call fail loudly rather than quietly cost money.
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("RERANKER", "noop")
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.fixture
async def rag_engine(request: pytest.FixtureRequest) -> AsyncGenerator[AsyncEngine | None, None]:
    if not _wants_database(request):
        yield None
        return
    engine = create_async_engine(os.environ["TEST_DATABASE_URL"], pool_pre_ping=True)
    yield engine
    await engine.dispose()


@pytest.fixture(autouse=True)
def _use_test_database(monkeypatch: pytest.MonkeyPatch, rag_engine: AsyncEngine | None) -> None:
    if rag_engine is None:
        return
    factory = async_sessionmaker(bind=rag_engine, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr(tenancy_module, "async_session_factory", factory)
    monkeypatch.setattr(db_module, "async_session_factory", factory)


@pytest.fixture
def session_factory(rag_engine: AsyncEngine | None) -> async_sessionmaker[AsyncSession]:
    assert rag_engine is not None, "this test needs @pytest.mark.db"
    return async_sessionmaker(bind=rag_engine, expire_on_commit=False, class_=AsyncSession)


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
    """A per-test Redis client, with the query cache flushed afterwards.

    The embedding cache lives in Redis, not in a table, so TRUNCATE does not reset
    it - and a cached vector leaking between tests would make a cache-miss test
    pass for the wrong reason.
    """
    client = Redis.from_url(get_settings().redis_url, decode_responses=True)
    monkeypatch.setattr(redis_module, "redis_client", client)
    try:
        yield
    finally:
        for pattern in ("ratelimit:*", "qemb:*", "w:*"):
            keys = await client.keys(pattern)
            if keys:
                await client.delete(*keys)
        await client.aclose()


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

    return await signup_owner(api, origin_headers, email="rag-owner@example.com")


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


def make_candidate(
    *,
    text_: str = "The Full Stack Java course costs 45000 rupees.",
    title: str | None = "Prospectus",
    heading_path: str | None = "Courses > Full Stack Java",
    url: str | None = None,
    filename: str | None = "prospectus.docx",
    page_start: int | None = 3,
    chunk_id: UUID | None = None,
    document_id: UUID | None = None,
    dense_rank: int | None = None,
    keyword_rank: int | None = None,
) -> Candidate:
    """A candidate with sensible defaults, so each test states only what it cares
    about."""
    return Candidate(
        chunk_id=chunk_id or uuid4(),
        document_id=document_id or uuid4(),
        text=text_,
        heading_path=heading_path,
        token_count=len(text_.split()),
        metadata={"page_start": page_start, "source_type": "file"},
        title=title,
        url=url,
        filename=filename,
        dense_rank=dense_rank,
        keyword_rank=keyword_rank,
    )


@pytest.fixture
def bot_context() -> BotContext:
    return BotContext(
        bot_id=uuid4(),
        kb_id=uuid4(),
        name="Demo Bot",
        institute_name="Demo Tech Academy",
        index_version=1,
        config={},
    )
