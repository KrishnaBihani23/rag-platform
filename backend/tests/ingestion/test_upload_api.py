"""Test groups 3 and 5: the upload API, and delete.

These go through the real ASGI app, so every request traverses the real
middleware stack - including the Origin/CSRF check, which is why each
state-changing call sends an Origin header.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings
from app.core.tenancy import tenant_session
from app.main import app
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.ingestion.storage import LocalFileStorage, build_object_key
from app.modules.tenants.services import create_tenant_with_defaults
from tests.ingestion import fixtures
from tests.ingestion.helpers import upload


@pytest.fixture(autouse=True)
def _no_real_dispatch(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Captures Celery dispatches instead of sending them.

    These tests are about the HTTP contract, not the pipeline, so the task must
    not run - and capturing the calls is also how the "enqueued only after commit"
    test observes the ordering.
    """
    from app.workers.tasks import ingestion as ingestion_tasks

    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        ingestion_tasks.process_document, "delay", lambda *args: calls.append(("process", *args))
    )
    monkeypatch.setattr(
        ingestion_tasks.remove_document_file,
        "delay",
        lambda *args: calls.append(("remove", *args)),
    )
    return calls


# --- type and size enforcement ------------------------------------------------


async def test_an_exe_renamed_to_pdf_is_rejected_on_its_magic_bytes(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    """The extension is a claim by the uploader. The bytes are the fact."""
    response = await upload(
        api,
        origin_headers,
        kb_id,
        filename="totally-a-prospectus.pdf",
        content=fixtures.windows_exe_bytes(),
        content_type="application/pdf",
    )

    assert response.status_code == 415, response.text
    body = response.json()
    assert body["error"]["code"] == "unsupported_file_type"
    # Reported as an exe, not as the pdf it claimed to be.
    assert body["error"]["detected"] == "exe"


async def test_a_file_over_the_limit_is_rejected_with_413(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    settings = get_settings()
    oversize = b"a" * (settings.max_upload_bytes + 1024)

    response = await upload(
        api, origin_headers, kb_id, filename="huge.txt", content=oversize, content_type="text/plain"
    )

    assert response.status_code == 413, response.text
    assert response.json()["error"]["code"] == "file_too_large"
    assert response.json()["error"]["max_upload_mb"] == settings.max_upload_mb


async def test_an_empty_file_is_rejected(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    response = await upload(api, origin_headers, kb_id, filename="empty.txt", content=b"")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_file"


async def test_a_zip_is_rejected_even_though_docx_is_also_a_zip(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    # A minimal, empty zip archive: right container, wrong contents.
    empty_zip = b"PK\x05\x06" + b"\x00" * 18
    response = await upload(api, origin_headers, kb_id, filename="archive.docx", content=empty_zip)
    assert response.status_code == 415


# --- duplicates ----------------------------------------------------------------


async def test_the_same_file_twice_is_a_409_naming_the_existing_document(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    content = b"Admission opens in June. Fees are 45000 rupees.\n"

    first = await upload(api, origin_headers, kb_id, filename="info.txt", content=content)
    assert first.status_code == 202, first.text
    document_id = first.json()["document_id"]

    # A different NAME, identical BYTES: the hash is what counts.
    second = await upload(api, origin_headers, kb_id, filename="info-copy.txt", content=content)

    assert second.status_code == 409
    body = second.json()
    assert body["error"]["code"] == "duplicate_document"
    # The client needs the id to point the user at the file they already have.
    assert body["error"]["document_id"] == document_id


async def test_a_deleted_document_does_not_block_re_uploading_the_same_file(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    content = b"Seasonal notice that gets replaced every year.\n"

    first = await upload(api, origin_headers, kb_id, filename="notice.txt", content=content)
    document_id = first.json()["document_id"]

    deleted = await api.request(
        "DELETE", f"/api/v1/documents/{document_id}", headers=origin_headers
    )
    assert deleted.status_code == 204

    again = await upload(api, origin_headers, kb_id, filename="notice.txt", content=content)
    assert again.status_code == 202, again.text
    assert again.json()["document_id"] != document_id


# --- paths -----------------------------------------------------------------------


async def test_a_traversal_filename_is_stored_as_data_and_never_used_as_a_path(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, owner: dict[str, Any]
) -> None:
    """The filename is kept, because the user should see what they uploaded. It
    just never reaches the filesystem.

    Real PDF bytes, so the upload is ACCEPTED and actually gets written - a file
    rejected at the type check would never reach the storage layer and so would
    prove nothing about path handling.
    """
    hostile = "../../etc/passwd.pdf"
    response = await upload(
        api,
        origin_headers,
        kb_id,
        filename=hostile,
        content=fixtures.pdf_with_hyphenated_break(),
        content_type="application/pdf",
    )
    assert response.status_code == 202, response.text
    payload = response.json()
    document_id = payload["document_id"]

    # Kept verbatim in the database...
    detail = (await api.get(f"/api/v1/documents/{document_id}")).json()
    assert detail["filename"] == hostile

    # ...but the storage key is built from ids and the SNIFFED kind only.
    storage = LocalFileStorage()
    expected_key = build_object_key(UUID(owner["tenant_id"]), UUID(document_id), "pdf")
    assert storage.exists(expected_key)
    assert ".." not in expected_key
    assert "passwd" not in expected_key

    # Nothing was written outside the upload root.
    root = Path(get_settings().upload_dir).resolve()
    written = [p for p in root.rglob("*") if p.is_file()]
    assert written, "the file should have been stored"
    assert all(str(p.resolve()).startswith(str(root)) for p in written)


# --- plan limit ---------------------------------------------------------------------


@pytest.fixture
async def plan_allowing_one_document() -> AsyncGenerator[None, None]:
    """Lowers the pilot plan's document limit to 1, and puts it back.

    `plans` is GLOBAL catalog data seeded by a migration, so it is deliberately
    not in the per-test TRUNCATE list - which means a change to it leaks into every
    later test unless it is undone here. (It did, once: every test that uploaded a
    second file started failing with plan_limit_reached.)
    """
    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.begin() as conn:
            original = await conn.scalar(text("SELECT limits FROM plans WHERE code = 'pilot'"))
            await conn.execute(
                text(
                    "UPDATE plans SET limits = jsonb_set(limits, '{max_documents}', '1'::jsonb) "
                    "WHERE code = 'pilot'"
                )
            )
        yield
        async with engine.begin() as conn:
            await conn.execute(
                text("UPDATE plans SET limits = CAST(:limits AS jsonb) WHERE code = 'pilot'"),
                {"limits": json.dumps(original)},
            )
    finally:
        await engine.dispose()


async def test_reaching_the_plan_document_limit_returns_plan_limit_reached(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    plan_allowing_one_document: None,
) -> None:
    """The pilot plan allows 1000 documents, which is impractical to reach in a
    test, so the plan's own limit is lowered instead of faking the count."""
    first = await upload(api, origin_headers, kb_id, filename="one.txt", content=b"First file.\n")
    assert first.status_code == 202, first.text

    second = await upload(api, origin_headers, kb_id, filename="two.txt", content=b"Second file.\n")

    assert second.status_code == 403
    body = second.json()
    assert body["error"]["code"] == "plan_limit_reached"
    assert body["error"]["max_documents"] == 1
    # The message has to tell a non-technical owner what to do about it.
    assert "upgrade" in body["error"]["message"].lower()


# --- authorisation -------------------------------------------------------------------


async def _make_viewer(tenant_id: str) -> None:
    """Demotes the signed-in owner to viewer, in place.

    Changing the role rather than creating a second user keeps the test about
    authorisation instead of about signup. It also exercises the real guarantee:
    the role is re-read from memberships on every request, so an existing session
    is downgraded immediately.

    Runs inside tenant_session, not the global factory: since Part 0.2 the
    memberships UPDATE policy requires an active tenant context, so a plain
    connection would match no rows and silently change nothing.
    """
    async with tenant_session(UUID(tenant_id)) as session:
        result = await session.execute(
            text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :tid"),
            {"tid": tenant_id},
        )
    assert result.rowcount == 1, "the demotion did not apply - check the RLS context"


async def test_a_viewer_cannot_upload(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, owner: dict[str, Any]
) -> None:
    await _make_viewer(owner["tenant_id"])

    response = await upload(api, origin_headers, kb_id, filename="x.txt", content=b"content\n")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


async def test_a_viewer_cannot_delete_or_reindex(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, owner: dict[str, Any]
) -> None:
    created = await upload(api, origin_headers, kb_id, filename="x.txt", content=b"content\n")
    document_id = created.json()["document_id"]

    await _make_viewer(owner["tenant_id"])

    deleted = await api.request(
        "DELETE", f"/api/v1/documents/{document_id}", headers=origin_headers
    )
    assert deleted.status_code == 403

    reindexed = await api.post(f"/api/v1/documents/{document_id}/reindex", headers=origin_headers)
    assert reindexed.status_code == 403


async def test_a_viewer_can_still_read(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, owner: dict[str, Any]
) -> None:
    await upload(api, origin_headers, kb_id, filename="x.txt", content=b"readable content\n")
    await _make_viewer(owner["tenant_id"])

    listed = await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1


async def test_upload_without_the_dashboard_origin_is_rejected(
    api: AsyncClient, kb_id: str
) -> None:
    response = await upload(api, {}, kb_id, filename="x.txt", content=b"content\n")
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden_origin"


async def test_upload_requires_a_session(kb_id: str, origin_headers: dict[str, str]) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as anonymous:
        response = await upload(
            anonymous, origin_headers, kb_id, filename="x.txt", content=b"content\n"
        )
    assert response.status_code == 401


# --- cross-tenant -----------------------------------------------------------------------


async def test_another_tenants_knowledge_base_is_a_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """Not a 403: a 403 would confirm the knowledge base exists."""
    other = await create_tenant_with_defaults(
        name="Other Institute", owner_email="other-owner@example.com"
    )

    response = await upload(
        api,
        origin_headers,
        str(other.knowledge_base_id),
        filename="x.txt",
        content=b"content\n",
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


async def test_an_unknown_knowledge_base_is_also_a_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    response = await upload(
        api, origin_headers, str(uuid4()), filename="x.txt", content=b"content\n"
    )
    assert response.status_code == 404


async def test_another_tenants_document_is_a_404_on_every_endpoint(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A second tenant with a real document of its own, so the id definitely
    exists - it is just not ours.

    Written directly rather than through the API because that tenant's owner has
    no password to log in with; what is being tested is our access to their id,
    not how the row got there.
    """
    other = await create_tenant_with_defaults(
        name="Other Institute", owner_email="other2@example.com"
    )

    async with tenant_session(other.tenant_id) as session:
        source = Source(
            tenant_id=other.tenant_id,
            kb_id=other.knowledge_base_id,
            type="file",
            url=None,
            crawl_config=None,
            status="ready",
        )
        session.add(source)
        await session.flush()
        document = Document(
            tenant_id=other.tenant_id,
            kb_id=other.knowledge_base_id,
            source_id=source.id,
            url=None,
            canonical_url=None,
            filename="theirs.txt",
            title="theirs.txt",
            content_hash="deadbeef",
            metadata_={"kind": "txt", "size_bytes": 10, "storage_key": "x/y/original.txt"},
            status="indexed",
            version=1,
        )
        session.add(document)
        await session.flush()
        foreign_document_id = document.id

    assert (await api.get(f"/api/v1/documents/{foreign_document_id}")).status_code == 404
    assert (await api.get(f"/api/v1/documents/{foreign_document_id}/chunks")).status_code == 404
    assert (
        await api.request(
            "DELETE", f"/api/v1/documents/{foreign_document_id}", headers=origin_headers
        )
    ).status_code == 404
    assert (
        await api.post(f"/api/v1/documents/{foreign_document_id}/reindex", headers=origin_headers)
    ).status_code == 404


# --- enqueue ordering ----------------------------------------------------------------------


async def test_the_task_is_enqueued_only_after_the_rows_are_committed(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    owner: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task enqueued BEFORE the commit can be picked up in the milliseconds
    before the row is visible, and the worker then fails on a document that is
    about to exist.

    Proved by making the dispatch explode: if it ran inside the transaction, the
    exception would roll the INSERT back and the document would not exist
    afterwards. The document surviving is therefore proof that the commit came
    first.
    """
    from app.workers.tasks import ingestion as ingestion_tasks

    def _explode(*args: str) -> None:
        raise RuntimeError("broker unreachable")

    monkeypatch.setattr(ingestion_tasks.process_document, "delay", _explode)

    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        client.cookies.set("rs_session", api.cookies["rs_session"])
        response = await upload(
            client, origin_headers, kb_id, filename="ordering.txt", content=b"ordering content\n"
        )

    # The dispatch failed, so the request did not succeed...
    assert response.status_code == 500

    # ...but the rows it had already committed are still there.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        document = await session.scalar(select(Document).where(Document.filename == "ordering.txt"))
    assert document is not None, (
        "the document was rolled back, which means the task was dispatched inside "
        "the transaction instead of after the commit"
    )


# --- delete --------------------------------------------------------------------------------------


async def test_delete_removes_chunks_immediately_and_queues_file_removal(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    owner: dict[str, Any],
    _no_real_dispatch: list[tuple[Any, ...]],
) -> None:
    created = await upload(
        api, origin_headers, kb_id, filename="fees.txt", content=b"Fees are 45000 rupees.\n"
    )
    document_id = created.json()["document_id"]

    # Insert chunks directly: the pipeline is not running in this test.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        for ordinal in range(3):
            session.add(
                Chunk(
                    tenant_id=UUID(owner["tenant_id"]),
                    kb_id=UUID(kb_id),
                    document_id=UUID(document_id),
                    ordinal=ordinal,
                    heading_path=None,
                    text=f"chunk {ordinal}",
                    token_count=3,
                    embedding=None,
                    metadata_={},
                    flags=[],
                    index_version=1,
                )
            )

    before = (await api.get(f"/api/v1/documents/{document_id}")).json()
    assert before["chunk_count"] == 3

    deleted = await api.request(
        "DELETE", f"/api/v1/documents/{document_id}", headers=origin_headers
    )
    assert deleted.status_code == 204

    # Gone from the API in the very next request - "deleted" has to mean "no
    # longer retrievable", not "will stop being retrievable shortly".
    assert (await api.get(f"/api/v1/documents/{document_id}")).status_code == 404
    listed = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents")).json()
    assert listed["total"] == 0

    # And the chunks are really gone from the table, not merely hidden.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        remaining = await session.scalar(
            text("SELECT count(*) FROM chunks WHERE document_id = :d"), {"d": document_id}
        )
    assert remaining == 0

    # File removal is deferred to a task: stale bytes on an unreachable disk are
    # not a disclosure, so they do not need to block the response.
    assert ("remove", owner["tenant_id"], document_id) in _no_real_dispatch


async def test_deleting_an_unknown_document_is_a_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    response = await api.request("DELETE", f"/api/v1/documents/{uuid4()}", headers=origin_headers)
    assert response.status_code == 404


# --- reads ----------------------------------------------------------------------------------------


async def test_documents_can_be_filtered_by_status_and_paginated(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    for index in range(3):
        created = await upload(
            api,
            origin_headers,
            kb_id,
            filename=f"doc{index}.txt",
            content=f"Content number {index}.\n".encode(),
        )
        assert created.status_code == 202, created.text

    everything = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents")).json()
    assert everything["total"] == 3
    assert len(everything["items"]) == 3

    pending = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents?status=pending")).json()
    assert pending["total"] == 3

    indexed = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents?status=indexed")).json()
    assert indexed["total"] == 0

    page = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents?limit=2&offset=0")).json()
    assert len(page["items"]) == 2
    assert page["total"] == 3


async def test_document_detail_includes_the_latest_job(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    created = await upload(api, origin_headers, kb_id, filename="x.txt", content=b"content\n")
    document_id = created.json()["document_id"]
    job_id = created.json()["job_id"]

    detail = (await api.get(f"/api/v1/documents/{document_id}")).json()
    assert detail["latest_job"]["id"] == job_id
    assert detail["latest_job"]["status"] == "queued"
    assert detail["latest_job"]["type"] == "upload"
    assert detail["kind"] == "txt"
    assert detail["chunk_count"] == 0


async def test_the_job_endpoint_returns_the_job(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    created = await upload(api, origin_headers, kb_id, filename="x.txt", content=b"content\n")
    job_id = created.json()["job_id"]

    response = await api.get(f"/api/v1/jobs/{job_id}")
    assert response.status_code == 200
    assert response.json()["id"] == job_id

    assert (await api.get(f"/api/v1/jobs/{uuid4()}")).status_code == 404


async def test_uploads_share_one_file_source_per_knowledge_base(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    """A "source" is where content comes from; for uploads that is the user's own
    files collectively, so a second upload must not create a second source."""
    first = await upload(api, origin_headers, kb_id, filename="a.txt", content=b"A content\n")
    second = await upload(api, origin_headers, kb_id, filename="b.txt", content=b"B content\n")
    assert first.status_code == 202 and second.status_code == 202

    first_detail = (await api.get(f"/api/v1/documents/{first.json()['document_id']}")).json()
    second_detail = (await api.get(f"/api/v1/documents/{second.json()['document_id']}")).json()
    assert first_detail["source_id"] == second_detail["source_id"]
