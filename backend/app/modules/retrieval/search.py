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


# Detected once per process and cached: the server's pgvector version cannot
# change under a running process without a restart, so asking on every search was
# an extra round trip per query for a constant.
_iterative_scan_supported: bool | None = None


async def init_vector_support(session: AsyncSession) -> bool:
    """Detects and caches iterative-scan support. Safe to call at startup; also
    called lazily on first search so the app does not need a live database
    connection just to boot."""
    global _iterative_scan_supported
    version_str = await get_pgvector_version(session)
    _iterative_scan_supported = (
        version_str is not None and _parse_version(version_str) >= _ITERATIVE_SCAN_MIN_VERSION
    )
    return _iterative_scan_supported


async def _supports_iterative_scan(session: AsyncSession) -> bool:
    if _iterative_scan_supported is None:
        return await init_vector_support(session)
    return _iterative_scan_supported


async def apply_iterative_scan(session: AsyncSession) -> bool:
    """Enables pgvector's iterative scan for the CURRENT STATEMENT only.

    SET LOCAL, never session-level: a session-level SET would leak onto whatever
    transaction runs next on a pooled connection.

    Without it, a small tenant's rows can be skipped entirely when the HNSW graph
    is dominated by a much larger tenant sharing the index - the search returns
    fewer than k results even though k rows exist for this tenant, which looks
    exactly like "we have no information about that".
    """
    if not await _supports_iterative_scan(session):
        return False
    await session.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))
    return True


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
    await apply_iterative_scan(session)

    result = await session.execute(
        select(Chunk)
        .where(Chunk.kb_id == kb_id)
        .order_by(Chunk.embedding.cosine_distance(embedding))
        .limit(k)
    )
    return list(result.scalars().all())
