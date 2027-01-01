"""Test group 1: the stale-content switch, and that it reaches every path.

A disabled document is the mechanism for "this page is WRONG now" - last year's
fees being the case that prompted it. The failure mode of a leaky filter is the
bot confidently quoting a superseded number, so each retrieval arm is checked
separately rather than only through the fused result.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select, text

from app.core.tenancy import tenant_session
from app.modules.ingestion.embedding import FakeEmbedder, embedding_cost_inr
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import dense_search, hybrid_search, keyword_search

pytestmark = pytest.mark.db

STALE_TEXT = "Fee circular 2025. The Full Stack Java programme costs 45000 rupees."
CURRENT_TEXT = "Fee structure 2026. The Full Stack Java programme costs 52000 rupees."


async def _seed(owner: dict[str, Any]) -> dict[str, UUID]:
    """Two documents: one current, one superseded. Returns their ids."""
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    embedder = FakeEmbedder()
    ids: dict[str, UUID] = {}

    async with tenant_session(tenant_id) as session:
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

        for label, body, filename in (
            ("current", CURRENT_TEXT, "fees-2026.md"),
            ("stale", STALE_TEXT, "fee-circular-2025.md"),
        ):
            document = Document(
                tenant_id=tenant_id,
                kb_id=kb_id,
                source_id=source.id,
                url=None,
                canonical_url=None,
                filename=filename,
                title=filename,
                content_hash=label,
                metadata_={"kind": "md"},
                status="indexed",
                version=1,
            )
            session.add(document)
            await session.flush()
            ids[label] = document.id
            session.add(
                Chunk(
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    document_id=document.id,
                    ordinal=0,
                    heading_path="Courses > Full Stack Java",
                    text=body,
                    token_count=20,
                    embedding=embedder.embed_query("full stack java fee"),
                    metadata_={"source_type": "file"},
                    flags=[],
                    index_version=1,
                )
            )
        await session.flush()
    return ids


async def _set_enabled(tenant_id: UUID, document_id: UUID, enabled: bool) -> None:
    async with tenant_session(tenant_id) as session:
        await session.execute(
            text("UPDATE documents SET enabled = :e WHERE id = :d"),
            {"e": enabled, "d": str(document_id)},
        )


async def _search(owner: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """The texts returned by each arm, for one query."""
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    vector = FakeEmbedder().embed_query("full stack java fee")

    async with tenant_session(tenant_id) as session:
        dense = await dense_search(
            session,
            tenant_id=tenant_id,
            kb_id=kb_id,
            index_version=1,
            query_vector=vector,
            limit=30,
        )
        keyword, _, _ = await keyword_search(
            session,
            tenant_id=tenant_id,
            kb_id=kb_id,
            index_version=1,
            query="45000 52000 fee",
            limit=30,
        )
        fused = await hybrid_search(
            session,
            tenant_id=tenant_id,
            kb_id=kb_id,
            index_version=1,
            query="45000 52000 fee",
            query_vector=vector,
        )
    return (
        [c.text for c in dense],
        [c.text for c in keyword],
        [c.text for c in fused.fused],
    )


# --- the switch -----------------------------------------------------------


async def test_both_documents_are_retrievable_while_enabled(owner: dict[str, Any]) -> None:
    await _seed(owner)
    dense, keyword, fused = await _search(owner)

    assert any("45000" in t for t in dense)
    assert any("45000" in t for t in keyword)
    assert any("45000" in t for t in fused)


async def test_a_disabled_document_disappears_from_every_retrieval_arm(
    owner: dict[str, Any],
) -> None:
    """Checked per arm. A filter that is present in the fused query but missing
    from one of the searches would still let a superseded chunk be quoted."""
    ids = await _seed(owner)
    await _set_enabled(UUID(owner["tenant_id"]), ids["stale"], False)

    dense, keyword, fused = await _search(owner)

    assert not any("45000" in t for t in dense), "dense still returns the disabled document"
    assert not any("45000" in t for t in keyword), "keyword still returns the disabled document"
    assert not any("45000" in t for t in fused), "fusion still returns the disabled document"

    # And the current one is untouched, so this is a filter rather than an outage.
    assert any("52000" in t for t in dense)
    assert any("52000" in t for t in fused)


async def test_re_enabling_brings_it_back(owner: dict[str, Any]) -> None:
    """Nothing is deleted, so this costs no re-embedding and no re-crawl."""
    ids = await _seed(owner)
    tenant_id = UUID(owner["tenant_id"])

    await _set_enabled(tenant_id, ids["stale"], False)
    dense, _, _ = await _search(owner)
    assert not any("45000" in t for t in dense)

    await _set_enabled(tenant_id, ids["stale"], True)
    dense, keyword, fused = await _search(owner)
    assert any("45000" in t for t in dense)
    assert any("45000" in t for t in keyword)
    assert any("45000" in t for t in fused)


async def test_the_chunks_are_still_there_while_disabled(owner: dict[str, Any]) -> None:
    """Disabling is not deleting: the row, its chunk and its embedding all stay."""
    ids = await _seed(owner)
    tenant_id = UUID(owner["tenant_id"])
    await _set_enabled(tenant_id, ids["stale"], False)

    async with tenant_session(tenant_id) as session:
        chunks = (
            (await session.execute(select(Chunk).where(Chunk.document_id == ids["stale"])))
            .scalars()
            .all()
        )
    assert len(chunks) == 1
    assert chunks[0].embedding is not None


# --- the endpoint ----------------------------------------------------------


async def test_the_endpoint_toggles_the_switch(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    ids = await _seed(owner)

    off = await api.patch(
        f"/api/v1/documents/{ids['stale']}", json={"enabled": False}, headers=origin_headers
    )
    assert off.status_code == 200
    assert off.json()["enabled"] is False

    on = await api.patch(
        f"/api/v1/documents/{ids['stale']}", json={"enabled": True}, headers=origin_headers
    )
    assert on.json()["enabled"] is True


async def test_another_tenants_document_is_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    response = await api.patch(
        f"/api/v1/documents/{uuid4()}", json={"enabled": False}, headers=origin_headers
    )
    assert response.status_code == 404


async def test_a_viewer_cannot_change_the_switch(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    ids = await _seed(owner)
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        result = await session.execute(
            text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :t"),
            {"t": owner["tenant_id"]},
        )
    assert result.rowcount == 1

    response = await api.patch(
        f"/api/v1/documents/{ids['stale']}", json={"enabled": False}, headers=origin_headers
    )
    assert response.status_code == 403


async def test_the_answerable_count_excludes_disabled_documents(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """ "In your chatbot" must mean what it says."""
    ids = await _seed(owner)
    kb_id = owner["kb_id"]

    before = await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents", headers=origin_headers)
    assert before.json()["answerable_chunk_count"] == 2

    await api.patch(
        f"/api/v1/documents/{ids['stale']}", json={"enabled": False}, headers=origin_headers
    )

    after = await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents", headers=origin_headers)
    assert after.json()["answerable_chunk_count"] == 1
    # The document itself is still listed - it is in the library, just not answered from.
    assert after.json()["total"] == 2
    stale = next(d for d in after.json()["items"] if d["filename"] == "fee-circular-2025.md")
    assert stale["enabled"] is False
    assert stale["chunk_count"] == 1


# --- embedding cost ---------------------------------------------------------


def test_embedding_cost_is_priced_from_the_configured_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings

    monkeypatch.setenv("EMBEDDING_PRICE_INR_PER_1M", "1.95")
    get_settings.cache_clear()
    assert embedding_cost_inr(1_000_000) == pytest.approx(1.95)
    assert embedding_cost_inr(100_000) == pytest.approx(0.195)
    assert embedding_cost_inr(0) == 0.0


def test_an_unpriced_embedder_reports_zero_rather_than_a_guess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings

    monkeypatch.setenv("EMBEDDING_PRICE_INR_PER_1M", "0")
    get_settings.cache_clear()
    assert embedding_cost_inr(1_000_000) == 0.0


# --- the active index version ------------------------------------------------------


async def test_chunk_counts_ignore_stale_index_versions(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A re-index leaves the old version's chunks in place so flipping back is
    instant. They must not be counted: a document re-indexed three times reported
    four times its real size, in a figure presented as "pieces your chatbot can
    use"."""
    ids = await _seed(owner)
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    embedder = FakeEmbedder()

    async with tenant_session(tenant_id) as session:
        for version in (2, 3):
            session.add(
                Chunk(
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    document_id=ids["current"],
                    ordinal=0,
                    heading_path="Old version",
                    text="A superseded index version of this chunk.",
                    token_count=8,
                    embedding=embedder.embed_query("x"),
                    metadata_={"source_type": "file"},
                    flags=[],
                    index_version=version,
                )
            )

    page = (
        await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents", headers=origin_headers)
    ).json()
    assert page["answerable_chunk_count"] == 2, "stale versions were counted"
    current = next(d for d in page["items"] if d["filename"] == "fees-2026.md")
    assert current["chunk_count"] == 1

    pieces = (
        await api.get(f"/api/v1/documents/{ids['current']}/chunks", headers=origin_headers)
    ).json()
    assert pieces["total"] == 1
    assert all("superseded" not in item["preview"] for item in pieces["items"])
