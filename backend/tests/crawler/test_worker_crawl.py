"""Test group 9: a crawl through a real, separate worker process.

Everything else in this suite runs the task in-process. This one puts it on the
broker and lets the worker-test service - a genuinely different container - pick
it up, which is the only way to check the parts that only exist across a process
boundary: JSON serialisation of the arguments, the worker's own engine and event
loop, and its view of the crawl queue.

The test site is served from THIS container and reached by the worker over the
compose network, which is why CRAWLER_ALLOW_PRIVATE_HOSTS is true in the test
environment (and refused in production by assert_crawler_config).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.tenancy import tenant_session
from app.modules.ingestion.models import Chunk
from app.workers.celery_app import celery_app
from tests.crawler.site import LocalSite

pytestmark = [pytest.mark.slow, pytest.mark.db]

PING_TIMEOUT_SECONDS = 10


@pytest.fixture
def live_crawl_worker() -> None:
    assert not celery_app.conf.task_always_eager, (
        "task_always_eager is on, so this would not use the broker at all - another "
        "test has leaked it"
    )
    replies = celery_app.control.ping(timeout=PING_TIMEOUT_SECONDS)
    assert replies, (
        "no Celery worker answered. Start one with `docker compose up -d worker-test` "
        "(make test / ./dev.ps1 test do this for you)."
    )
    assert os.environ.get("DATABASE_URL") == os.environ.get("TEST_DATABASE_URL"), (
        "DATABASE_URL must point at the test database so the worker can see the rows "
        "this test creates. Run the suite with `make test` or `./dev.ps1 test`."
    )


async def _wait_for_job(
    api: AsyncClient, job_id: str, timeout_seconds: float = 180.0
) -> dict[str, Any]:
    """Polls until the job finishes. Nothing to await: the work is in another
    process, so the only honest thing to do is observe."""
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        response = await api.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in ("succeeded", "partial", "failed"):
            return last
        await asyncio.sleep(1.0)
    raise AssertionError(f"job {job_id} never finished within {timeout_seconds}s; last={last}")


async def test_a_real_worker_crawls_the_local_site_and_indexes_it(
    live_crawl_worker: None,
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    # network_url, not base_url: 127.0.0.1 in the worker's container is the
    # worker, not us.
    start_url = site.network_url + "/"

    response = await api.post(
        f"/api/v1/knowledge-bases/{kb_id}/sources/website",
        json={"url": start_url, "max_pages": 10},
        headers=origin_headers,
    )
    assert response.status_code == 202, response.text
    accepted = response.json()

    job = await _wait_for_job(api, accepted["job_id"])

    assert job["status"] in ("succeeded", "partial"), job
    stats = job["stats"]
    assert stats["documents_indexed"] >= 2, stats
    assert stats["chunks"] > 0

    # The worker really wrote chunks, with real vectors, under the right tenant.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        chunks = (await session.execute(select(Chunk).order_by(Chunk.ordinal))).scalars().all()
    assert chunks
    for chunk in chunks:
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 1536
        # EMBEDDER=fake on the test worker: a test must never spend the real key.
        assert chunk.metadata_["embedding_model"] == "fake/deterministic"

    # The crawl's own chunks. Chunks from the brochure PDF the crawl found and
    # handed to the FILE pipeline are legitimately source_type "file" - that
    # reuse is the point, so they are counted separately rather than asserted
    # away.
    website_chunks = [c for c in chunks if c.metadata_["source_type"] == "website"]
    assert website_chunks, "the crawl itself produced no chunks"
    for chunk in website_chunks:
        assert str(chunk.metadata_["url"]).startswith("http")

    file_chunks = [c for c in chunks if c.metadata_["source_type"] == "file"]
    if file_chunks:
        # The linked PDF went through process_document on the same worker.
        assert all(c.metadata_["filename"] == "brochure.pdf" for c in file_chunks)

    pages = (await api.get(f"/api/v1/sources/{accepted['source_id']}/pages?limit=100")).json()
    assert pages["total"] > 0
    assert any(item["status"] == "indexed" for item in pages["items"])
