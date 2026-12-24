"""Shared seeding helpers for the RLS/tenancy tests. Not a test module itself."""

from __future__ import annotations

import random
from uuid import UUID

from app.core.config import EMBEDDING_DIMENSIONS
from app.core.tenancy import tenant_session
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.tenants.services import NewTenant, create_tenant_with_defaults


def random_embedding(seed: int | None = None) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-1, 1) for _ in range(EMBEDDING_DIMENSIONS)]


async def seed_tenant(name: str, owner_email: str) -> NewTenant:
    return await create_tenant_with_defaults(name=name, owner_email=owner_email)


async def add_document_with_chunk(
    tenant_id: UUID,
    kb_id: UUID,
    canary_text: str,
    embedding: list[float] | None = None,
) -> tuple[UUID, UUID]:
    """Inserts one source + one document + one chunk in `tenant_id`'s context,
    returning the document and chunk ids."""
    async with tenant_session(tenant_id) as session:
        source = Source(tenant_id=tenant_id, kb_id=kb_id, type="file", status="ready")
        session.add(source)
        await session.flush()

        document = Document(
            tenant_id=tenant_id,
            kb_id=kb_id,
            source_id=source.id,
            title="Seeded doc",
            status="indexed",
            metadata_={},
            version=1,
        )
        session.add(document)
        await session.flush()

        chunk = Chunk(
            tenant_id=tenant_id,
            kb_id=kb_id,
            document_id=document.id,
            ordinal=0,
            text=canary_text,
            embedding=embedding if embedding is not None else random_embedding(),
            metadata_={},
            flags=[],
        )
        session.add(chunk)
        await session.flush()

        return document.id, chunk.id


async def add_bulk_chunks(tenant_id: UUID, kb_id: UUID, count: int, *, seed: int) -> list[UUID]:
    """Inserts one document + `count` chunks with random embeddings in
    `tenant_id`'s context, returning the chunk ids. Used to simulate a
    large/small tenant sharing the chunks.embedding HNSW index."""
    async with tenant_session(tenant_id) as session:
        source = Source(tenant_id=tenant_id, kb_id=kb_id, type="file", status="ready")
        session.add(source)
        await session.flush()

        document = Document(
            tenant_id=tenant_id,
            kb_id=kb_id,
            source_id=source.id,
            title="Bulk doc",
            status="indexed",
            metadata_={},
            version=1,
        )
        session.add(document)
        await session.flush()

        chunks = [
            Chunk(
                tenant_id=tenant_id,
                kb_id=kb_id,
                document_id=document.id,
                ordinal=i,
                text=f"bulk chunk {i}",
                embedding=random_embedding(seed=seed * 100_000 + i),
                metadata_={},
                flags=[],
            )
            for i in range(count)
        ]
        session.add_all(chunks)
        await session.flush()

        return [c.id for c in chunks]
