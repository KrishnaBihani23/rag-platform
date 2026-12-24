"""Vector similarity search within one knowledge base.

RLS (chunks' tenant_isolation policy) confines this to the caller's tenant
regardless of how many other tenants' chunks share the same HNSW index - the
query itself never filters by tenant_id explicitly. Must be called with a
session opened via app.core.tenancy.tenant_session.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.ingestion.models import Chunk

# pgvector's HNSW iterative scan (hnsw.iterative_scan) was added in pgvector 0.8.0.
_ITERATIVE_SCAN_MIN_VERSION = (0, 8, 0)


def _parse_version(version_str: str) -> tuple[int, ...]:
    parts = tuple(int(p) for p in version_str.split(".")[:3])
    return parts + (0,) * (3 - len(parts))


async def get_pgvector_version(session: AsyncSession) -> str | None:
    version = await session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    return str(version) if version is not None else None


async def _supports_iterative_scan(session: AsyncSession) -> bool:
    version_str = await get_pgvector_version(session)
    if version_str is None:
        return False
    return _parse_version(version_str) >= _ITERATIVE_SCAN_MIN_VERSION


async def search_chunks_by_embedding(
    session: AsyncSession, kb_id: UUID, embedding: list[float], k: int = 10
) -> list[Chunk]:
    """Top-k nearest chunks in one knowledge base, by cosine distance.

    On pgvector >= 0.8, sets hnsw.iterative_scan = 'relaxed_order' for this
    statement only (SET LOCAL - never session-level): without it, a small
    tenant's rows can be skipped entirely when the HNSW graph is dominated by a
    much larger tenant sharing the same index, returning fewer than k results
    even though k rows exist for this tenant.
    """
    if await _supports_iterative_scan(session):
        await session.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))

    result = await session.execute(
        select(Chunk)
        .where(Chunk.kb_id == kb_id)
        .order_by(Chunk.embedding.cosine_distance(embedding))
        .limit(k)
    )
    return list(result.scalars().all())
