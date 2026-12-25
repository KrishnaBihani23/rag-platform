"""Test group 6: a real Celery worker, a real broker, a real file.

This is the only ingestion test with no eager mode and no in-process shortcut: the
document is uploaded over HTTP, a separate worker process picks the task off Redis,
and the test watches the database until the document is indexed.

It is worth the awkwardness because every faster test stubs out exactly the parts
that break in production - serialisation across the broker, the worker's own event
loop and engine, and the worker's view of the shared uploads volume.

The worker must therefore be running. The fixture FAILS rather than skips when it
is not: a silently skipped integration test is worse than none, because the suite
goes green while the thing it exists to check has never run.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import select, text

from app.core.config import EMBEDDING_DIMENSIONS, get_settings
from app.core.tenancy import tenant_session
from app.modules.ingestion.models import Chunk
from app.modules.ingestion.storage import document_prefix, get_file_storage
from app.workers.celery_app import celery_app
from tests.ingestion.helpers import upload, wait_for_status

PING_TIMEOUT_SECONDS = 10

# Captured at import, BEFORE the autouse _isolated_settings fixture redirects
# UPLOAD_DIR to a per-test temporary directory. That redirection is right for
# every other test and wrong for this one: a tmp_path inside this container is
# invisible to the worker's container, so the worker would find no file at all.
# This is the one test that must use the shared `uploads` volume.
SHARED_UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "/data/uploads")


@pytest.fixture
def live_worker() -> None:
    assert not celery_app.conf.task_always_eager, (
        "task_always_eager is on, so this test would not use the real broker at "
        "all - another test has leaked it (every eager fixture must restore it)"
    )
    replies = celery_app.control.ping(timeout=PING_TIMEOUT_SECONDS)
    assert replies, (
        "no Celery worker answered on the broker. Start one with "
        "`docker compose up -d worker` (make test / ./dev.ps1 test do this for you)."
    )


@pytest.fixture
def worker_shares_our_database() -> None:
    """The worker is a separate PROCESS, so no fixture can repoint its database.

    `make test` / `./dev.ps1 test` start the `worker-test` service, which is
    configured with the test database, the fake embedder and its own broker
    database, and run pytest with DATABASE_URL and REDIS_URL set to match. If they
    do not match, this test would upload into a database the worker cannot read,
    so it fails with that instruction rather than hanging until the timeout.
    """
    assert os.environ.get("DATABASE_URL") == os.environ.get("TEST_DATABASE_URL"), (
        "DATABASE_URL must point at the test database for this test, so that the "
        "worker-test service and this process share it. Run the suite with "
        "`make test` or `./dev.ps1 test`, which set this up."
    )


@pytest.fixture
def shared_uploads(
    monkeypatch: pytest.MonkeyPatch, _isolated_settings: None
) -> Generator[None, None, None]:
    """Puts UPLOAD_DIR back to the volume both containers share.

    Declared after _isolated_settings so this override wins, and the settings
    cache is cleared on both sides of the test.
    """
    monkeypatch.setenv("UPLOAD_DIR", SHARED_UPLOAD_DIR)
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.mark.slow
async def test_a_real_worker_indexes_an_uploaded_text_file(
    live_worker: None,
    worker_shares_our_database: None,
    shared_uploads: None,
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    owner: dict[str, Any],
) -> None:
    content = (
        b"# Admissions\n\n"
        b"Applications for the 2026 intake open in June. The application fee is "
        b"500 rupees and is non-refundable.\n\n"
        b"## Documents required\n\n"
        b"- Class 12 marksheet\n"
        b"- Aadhaar card\n"
    )

    response = await upload(api, origin_headers, kb_id, filename="admissions.md", content=content)
    assert response.status_code == 202, response.text
    document_id = response.json()["document_id"]

    # Nothing to await: the work is in another process, so the only honest thing
    # to do is observe until it lands.
    detail = await wait_for_status(
        api, document_id, expected={"indexed", "failed"}, timeout_seconds=90
    )

    assert detail["status"] == "indexed", f"the worker failed the document: {detail}"
    assert detail["chunk_count"] > 0
    assert detail["latest_job"]["status"] == "succeeded"
    assert detail["latest_job"]["stats"]["chunks"] == detail["chunk_count"]

    # The chunks really are in the database, with real vectors, written by the
    # worker's own connection under the right tenant context.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        chunks = (
            (
                await session.execute(
                    select(Chunk)
                    .where(Chunk.document_id == UUID(document_id))
                    .order_by(Chunk.ordinal)
                )
            )
            .scalars()
            .all()
        )
        assert chunks
        # No `or []` fallback here: pgvector hands back a numpy array, whose truth
        # value is ambiguous for more than one element.
        for chunk in chunks:
            assert chunk.embedding is not None
            assert len(chunk.embedding) == EMBEDDING_DIMENSIONS

        # The worker used the fake embedder, not the real key.
        assert all(
            chunk.metadata_["embedding_model"] == "fake/deterministic" for chunk in chunks
        ), "the worker must be configured with EMBEDDER=fake for this test"

        # And the heading structure survived the round trip through the broker.
        assert any(chunk.heading_path == "Admissions > Documents required" for chunk in chunks)

    # Clean up the file explicitly: it was written to the SHARED volume, which no
    # per-test temporary directory reclaims. (The rows are handled by the autouse
    # TRUNCATE.)
    get_file_storage().delete_prefix(document_prefix(UUID(owner["tenant_id"]), UUID(document_id)))
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        await session.execute(text("DELETE FROM chunks WHERE document_id = :d"), {"d": document_id})
