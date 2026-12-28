"""Fixtures for the widget suite.

Re-exports the RAG suite's database and client fixtures, and adds what every
widget test needs: a live bot with something to retrieve, a way to mint tokens,
and fakes for the model so no test can spend money.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy import select, text

from app.core.config import get_settings
from app.core.tenancy import tenant_session
from app.modules.generation.llm import FakeLLM
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import Reranker
from app.modules.tenants.models import Bot
from app.modules.widget import tokens
from tests.rag.conftest import (  # noqa: F401 - re-exported as fixtures
    _clean_tables,
    _isolated_redis,
    _rag_settings,
    _use_test_database,
    api,
    origin_headers,
    owner,
    rag_engine,
    session_factory,
)

ALLOWED_ORIGIN = "https://www.example.com"
ALLOWED_DOMAIN = "https://example.com"


class AlwaysRelevant(Reranker):
    @property
    def model_name(self) -> str:
        return "always-relevant"

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        for candidate in candidates:
            candidate.rerank_score = 9.0
        return list(candidates)


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    """A recording FakeLLM, wired into the widget's handlers.

    The recording is what lets a test assert the model was NEVER called - which
    is the whole claim of the quota and rate-limit protections.
    """
    llm = FakeLLM(mode="cited")
    monkeypatch.setattr("app.modules.generation.llm.get_llm", lambda: llm)
    monkeypatch.setattr("app.modules.ingestion.embedding.get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr("app.modules.retrieval.rerank.get_reranker", lambda: AlwaysRelevant())
    return llm


async def seed_bot(
    owner: dict[str, Any],  # noqa: F811
    *,
    status: str = "live",
    domains: list[str] | None = None,
    config: dict[str, Any] | None = None,
    with_chunk: bool = True,
) -> dict[str, Any]:
    """Configures the owner's bot for the widget and gives it one chunk."""
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    embedder = FakeEmbedder()

    async with tenant_session(tenant_id) as session:
        bot = await session.scalar(select(Bot).where(Bot.kb_id == kb_id))
        assert bot is not None
        bot.status = status
        bot.allowed_domains = [ALLOWED_DOMAIN] if domains is None else domains
        bot.config = config or {}
        bot_id, site_key = bot.id, bot.site_key

        if with_chunk:
            source = Source(
                tenant_id=tenant_id,
                kb_id=kb_id,
                type="file",
                url=None,
                crawl_config=None,
                status="ready",
            )
            session.add(source)
            await session.flush()
            document = Document(
                tenant_id=tenant_id,
                kb_id=kb_id,
                source_id=source.id,
                url=None,
                canonical_url=None,
                filename="prospectus.docx",
                title="Prospectus",
                content_hash="h1",
                metadata_={"kind": "docx"},
                status="indexed",
                version=1,
            )
            session.add(document)
            await session.flush()
            session.add(
                Chunk(
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    document_id=document.id,
                    ordinal=0,
                    heading_path="Courses > Full Stack Java",
                    text="The Full Stack Java course costs 52000 rupees for six months.",
                    token_count=14,
                    embedding=embedder.embed_query("fees"),
                    metadata_={"source_type": "file", "page_start": 2},
                    flags=[],
                    index_version=1,
                )
            )
            await session.flush()

    return {
        "tenant_id": tenant_id,
        "bot_id": bot_id,
        "site_key": site_key,
        "kb_id": kb_id,
    }


@pytest.fixture
async def bot(owner: dict[str, Any]) -> dict[str, Any]:  # noqa: F811
    """A live bot allowed on example.com, with one retrievable chunk."""
    return await seed_bot(owner)


def make_token(bot: dict[str, Any], *, visitor_id: str = "visitor-1", preview: bool = False) -> str:
    token, _ = tokens.issue(
        tenant_id=bot["tenant_id"],
        bot_id=bot["bot_id"],
        visitor_id=visitor_id,
        origin=ALLOWED_ORIGIN,
        preview=preview,
    )
    return token


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def plan_limits_restored() -> AsyncGenerator[None, None]:
    """Saves and restores plans.limits.

    `plans` is global and never truncated, so a test that edits it leaks into
    every later test - which already cost a debugging session on day 6.
    """
    import os

    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(os.environ["TEST_DATABASE_URL"])
    async with engine.begin() as conn:
        saved = (await conn.execute(text("SELECT id, limits::text FROM plans"))).all()
    try:
        yield
    finally:
        async with engine.begin() as conn:
            for plan_id, limits in saved:
                await conn.execute(
                    text("UPDATE plans SET limits = CAST(:l AS jsonb) WHERE id = :i"),
                    {"l": limits, "i": plan_id},
                )
        await engine.dispose()


@pytest.fixture(autouse=True)
def _pinned_minute_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-minute counters are fixed windows; pin the window so a test that
    happens to run across a minute boundary is not reset halfway through."""
    monkeypatch.setattr("app.modules.widget.limits._minute_stamp", lambda: "202601010000")


@pytest.fixture(autouse=True)
def _widget_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WIDGET_TOKEN_SECRET", "test-secret-not-the-default-0123456789abcdef")
    monkeypatch.setenv("WIDGET_ORIGIN", "http://localhost:8000")
    get_settings.cache_clear()
