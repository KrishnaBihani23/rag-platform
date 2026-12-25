"""Shared helpers for the ingestion tests. Not a test module."""

from __future__ import annotations

import asyncio
from typing import Any

from httpx import AsyncClient

PASSWORD = "correct-horse-battery"


async def signup_owner(
    api: AsyncClient,
    origin_headers: dict[str, str],
    *,
    email: str = "ingest-owner@example.com",
    institute_name: str = "Sunrise Institute",
) -> dict[str, Any]:
    """Signs up an owner and returns their ids, including the default kb_id."""
    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": "Ingest Owner",
            "email": email,
            "password": PASSWORD,
            "institute_name": institute_name,
        },
        headers=origin_headers,
    )
    assert response.status_code == 201, response.text
    me = response.json()

    kbs = await api.get("/api/v1/knowledge-bases")
    assert kbs.status_code == 200, kbs.text
    knowledge_bases = kbs.json()
    assert knowledge_bases, "signup should have created a default knowledge base"

    return {
        "user_id": me["user"]["id"],
        "tenant_id": me["active_tenant"]["id"],
        "kb_id": knowledge_bases[0]["id"],
        "email": email,
    }


async def upload(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    *,
    filename: str,
    content: bytes,
    content_type: str = "application/octet-stream",
) -> Any:
    """POSTs one file to the upload endpoint, returning the raw response."""
    return await api.post(
        f"/api/v1/knowledge-bases/{kb_id}/files",
        files={"file": (filename, content, content_type)},
        headers=origin_headers,
    )


async def wait_for_status(
    api: AsyncClient,
    document_id: str,
    *,
    expected: set[str],
    timeout_seconds: float = 60.0,
    interval_seconds: float = 0.5,
) -> dict[str, Any]:
    """Polls a document until its status is one of `expected`, or times out.

    For the real-worker test: the work happens in another process, so there is
    nothing to await - only to observe. Fails loudly on timeout rather than
    returning the last state, so a stuck worker is a test failure and not a
    confusing assertion error further down.
    """
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        response = await api.get(f"/api/v1/documents/{document_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in expected:
            return last
        await asyncio.sleep(interval_seconds)

    raise AssertionError(
        f"document {document_id} never reached {expected} within {timeout_seconds}s; "
        f"last status={last.get('status')!r} job={last.get('latest_job')}"
    )
