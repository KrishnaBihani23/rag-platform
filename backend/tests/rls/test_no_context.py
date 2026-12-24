"""Required test 2: no context = no data.

As rag_app with no app.tenant_id set, SELECT from every tenant table returns 0
rows - app_current_tenant() is NULL, which matches no rows (fail closed).
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from tests.rls.helpers import add_document_with_chunk, seed_tenant

_TENANT_TABLES = (
    "subscriptions",
    "knowledge_bases",
    "bots",
    "sources",
    "ingestion_jobs",
    "documents",
    "chunks",
    "memberships",
    "tenants",
)


@pytest.fixture
async def seeded_tenant() -> None:
    """Seeds one real tenant (with a document+chunk) so the tables under test are
    non-empty - proving the 0-row result below is RLS, not just an empty table."""
    tenant = await seed_tenant("No Context Tenant", "no-context@example.com")
    await add_document_with_chunk(tenant.tenant_id, tenant.knowledge_base_id, "canary")


async def test_no_context_returns_zero_rows_everywhere(
    seeded_tenant: None, test_engine: AsyncEngine
) -> None:
    async with test_engine.connect() as conn:
        for table in _TENANT_TABLES:
            count = (await conn.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()
            assert count == 0, f"{table} returned {count} rows with no tenant context set"
