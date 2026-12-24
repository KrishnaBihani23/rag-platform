"""Required test 9: small-tenant vector search.

Tenant B has 2,000 chunks with random embeddings, tenant A has 20, sharing
the same chunks.embedding HNSW index. Searching A's knowledge base for top 10
must return exactly 10 rows, all from A - proving RLS confines the ANN scan
to A regardless of how the shared index is dominated by B, and that
search_chunks_by_embedding's iterative_scan setting (see
app.modules.retrieval.search) is doing its job.
"""

from __future__ import annotations

import pytest

from app.core.tenancy import tenant_session
from app.modules.retrieval.search import search_chunks_by_embedding
from tests.rls.helpers import add_bulk_chunks, random_embedding, seed_tenant


@pytest.mark.slow
async def test_small_tenant_gets_full_k_results_despite_large_shared_index() -> None:
    tenant_a = await seed_tenant("Small Tenant", "small-tenant@example.com")
    tenant_b = await seed_tenant("Big Tenant", "big-tenant@example.com")

    chunk_ids_a = set(
        await add_bulk_chunks(tenant_a.tenant_id, tenant_a.knowledge_base_id, 20, seed=1)
    )
    await add_bulk_chunks(tenant_b.tenant_id, tenant_b.knowledge_base_id, 2000, seed=2)

    async with tenant_session(tenant_a.tenant_id) as session:
        results = await search_chunks_by_embedding(
            session, tenant_a.knowledge_base_id, random_embedding(seed=99), k=10
        )

    assert len(results) == 10
    assert {chunk.id for chunk in results} <= chunk_ids_a
