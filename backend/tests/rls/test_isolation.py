"""Required tests 3, 4, 5: cross-tenant isolation, WITH CHECK, composite FK."""

from __future__ import annotations

from typing import NamedTuple
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError

from app.core.tenancy import tenant_session
from app.modules.ingestion.models import Chunk, Document, KnowledgeBase
from app.modules.retrieval.search import search_chunks_by_embedding
from app.modules.tenants.models import Bot
from app.modules.tenants.services import NewTenant
from tests.rls.helpers import add_document_with_chunk, random_embedding, seed_tenant


class TwoTenants(NamedTuple):
    tenant_a: NewTenant
    tenant_b: NewTenant
    canary_a: str
    canary_b: str
    doc_a_id: UUID
    chunk_a_id: UUID
    doc_b_id: UUID
    chunk_b_id: UUID
    embedding_b: list[float]


@pytest.fixture
async def two_tenants() -> TwoTenants:
    tenant_a = await seed_tenant("Tenant A", "owner-a@example.com")
    tenant_b = await seed_tenant("Tenant B", "owner-b@example.com")

    canary_a = f"canary-sentence-a-{uuid4().hex}"
    canary_b = f"canary-sentence-b-{uuid4().hex}"
    embedding_b = random_embedding(seed=1)

    doc_a_id, chunk_a_id = await add_document_with_chunk(
        tenant_a.tenant_id, tenant_a.knowledge_base_id, canary_a
    )
    doc_b_id, chunk_b_id = await add_document_with_chunk(
        tenant_b.tenant_id, tenant_b.knowledge_base_id, canary_b, embedding=embedding_b
    )

    return TwoTenants(
        tenant_a,
        tenant_b,
        canary_a,
        canary_b,
        doc_a_id,
        chunk_a_id,
        doc_b_id,
        chunk_b_id,
        embedding_b,
    )


# --- Required test 3: isolation ---------------------------------------------


async def test_b_rows_invisible_in_a_context(two_tenants: TwoTenants) -> None:
    t = two_tenants

    async with tenant_session(t.tenant_a.tenant_id) as session:
        doc_ids = {d for (d,) in (await session.execute(select(Document.id))).all()}
        assert t.doc_b_id not in doc_ids
        assert t.doc_a_id in doc_ids

        chunk_ids = {c for (c,) in (await session.execute(select(Chunk.id))).all()}
        assert t.chunk_b_id not in chunk_ids
        assert t.chunk_a_id in chunk_ids

        bot_ids = {b for (b,) in (await session.execute(select(Bot.id))).all()}
        assert t.tenant_b.bot_id not in bot_ids
        assert t.tenant_a.bot_id in bot_ids


async def test_fulltext_search_for_b_canary_returns_nothing_in_a_context(
    two_tenants: TwoTenants,
) -> None:
    t = two_tenants

    async with tenant_session(t.tenant_a.tenant_id) as session:
        rows = (
            await session.execute(
                text("SELECT id FROM chunks WHERE tsv @@ plainto_tsquery('simple', :q)"),
                {"q": t.canary_b},
            )
        ).all()
        assert rows == []


async def test_vector_search_with_b_embedding_returns_only_a_chunks(
    two_tenants: TwoTenants,
) -> None:
    t = two_tenants

    async with tenant_session(t.tenant_a.tenant_id) as session:
        results = await search_chunks_by_embedding(
            session, t.tenant_a.knowledge_base_id, t.embedding_b, k=10
        )
        assert len(results) == 1
        assert results[0].id == t.chunk_a_id


# --- Required test 4: WITH CHECK ---------------------------------------------


async def test_insert_with_foreign_tenant_id_fails(two_tenants: TwoTenants) -> None:
    t = two_tenants

    with pytest.raises(DBAPIError):
        async with tenant_session(t.tenant_a.tenant_id) as session:
            session.add(KnowledgeBase(tenant_id=t.tenant_b.tenant_id, name="smuggled into B"))
            await session.flush()


async def test_update_to_foreign_tenant_id_fails(two_tenants: TwoTenants) -> None:
    t = two_tenants

    with pytest.raises(DBAPIError):
        async with tenant_session(t.tenant_a.tenant_id) as session:
            await session.execute(
                text("UPDATE bots SET tenant_id = :tb WHERE id = :bot_id"),
                {"tb": str(t.tenant_b.tenant_id), "bot_id": str(t.tenant_a.bot_id)},
            )


# --- Required test 5: composite FK -------------------------------------------


async def test_chunk_referencing_foreign_tenant_document_fails(two_tenants: TwoTenants) -> None:
    t = two_tenants

    with pytest.raises(DBAPIError):
        async with tenant_session(t.tenant_a.tenant_id) as session:
            chunk = Chunk(
                tenant_id=t.tenant_a.tenant_id,
                kb_id=t.tenant_a.knowledge_base_id,
                document_id=t.doc_b_id,  # belongs to tenant B
                ordinal=99,
                text="should never be inserted",
                metadata_={},
                flags=[],
            )
            session.add(chunk)
            await session.flush()
