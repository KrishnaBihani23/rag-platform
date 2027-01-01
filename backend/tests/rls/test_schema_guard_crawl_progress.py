"""Test group 6: the columns migration 0013 added are constrained as intended.

tests/rls/test_schema_guard.py already fails if any TABLE lacks row level
security; 0013 added no tables, so the thing worth asserting here is that the new
columns cannot hold a value the application does not understand. A `stage` of
"reticulating splines" would reach the dashboard and be rendered verbatim.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.modules.ingestion.crawler.crawl import (
    STAGE_CHECKING_ROBOTS,
    STAGE_DISCOVERING,
    STAGE_DONE,
    STAGE_FINISHING,
    STAGE_PROCESSING,
    STAGE_QUEUED,
    STAGE_READING_PAGES,
    STAGE_READING_SITEMAP,
)

pytestmark = pytest.mark.asyncio

EXPECTED_STAGES = {
    STAGE_QUEUED,
    STAGE_CHECKING_ROBOTS,
    STAGE_READING_SITEMAP,
    STAGE_DISCOVERING,
    STAGE_READING_PAGES,
    STAGE_PROCESSING,
    STAGE_FINISHING,
    STAGE_DONE,
}


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine, None]:
    created = create_async_engine(os.environ["TEST_DATABASE_URL"])
    yield created
    await created.dispose()


async def _constraint(engine: AsyncEngine, name: str) -> str:
    async with engine.connect() as conn:
        value = await conn.scalar(
            text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :name"),
            {"name": name},
        )
    assert value is not None, f"{name} is missing"
    return str(value)


async def test_every_stage_the_worker_writes_is_one_the_database_accepts(
    engine: AsyncEngine,
) -> None:
    definition = await _constraint(engine, "ingestion_jobs_stage_check")
    for stage in EXPECTED_STAGES:
        assert f"'{stage}'" in definition, stage


async def test_the_database_rejects_a_stage_the_application_does_not_know(
    engine: AsyncEngine,
) -> None:
    definition = await _constraint(engine, "ingestion_jobs_stage_check")
    assert "reticulating" not in definition
    # NULL is allowed: a job type that has no stages (an upload) writes none.
    assert "IS NULL" in definition


async def test_a_cancelled_crawl_is_a_status_the_database_accepts(
    engine: AsyncEngine,
) -> None:
    """Cancel used to be recorded as 'failed', which is a lie once a cancelled
    crawl keeps the forty pages it had already added."""
    definition = await _constraint(engine, "ingestion_jobs_status_check")
    for status in ("queued", "running", "succeeded", "partial", "failed", "cancelled"):
        assert f"'{status}'" in definition, status


async def test_the_per_page_timings_exist_and_are_nullable(engine: AsyncEngine) -> None:
    """Nullable because a page that was never fetched has no timings, and
    recording zero would make the median per-page cost meaningless."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT column_name, data_type, is_nullable
                    FROM information_schema.columns
                    WHERE table_name = 'crawl_pages'
                      AND column_name IN ('fetch_ms', 'browser_ms', 'extract_ms')
                    ORDER BY column_name
                    """
                )
            )
        ).all()
    assert [row[0] for row in rows] == ["browser_ms", "extract_ms", "fetch_ms"]
    assert all(row[1] == "integer" for row in rows)
    assert all(row[2] == "YES" for row in rows)


async def test_the_progress_counters_default_to_zero_rather_than_null(
    engine: AsyncEngine,
) -> None:
    """A NULL counter renders as blank in the card, which reads as broken."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT column_name, is_nullable, column_default
                    FROM information_schema.columns
                    WHERE table_name = 'ingestion_jobs'
                      AND column_name IN ('pages_found', 'pages_read', 'pages_added')
                    ORDER BY column_name
                    """
                )
            )
        ).all()
    assert len(rows) == 3
    for name, nullable, default in rows:
        assert nullable == "NO", name
        assert default is not None and "0" in default, name
