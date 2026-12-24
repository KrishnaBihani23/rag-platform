"""Required test 8: resolve_site_key().

Resolves a known site_key to the right tenant_id/bot_id/status (with no tenant
context at all - this is the public widget's entry point), returns nothing for
an unknown key, and rag_app still cannot SELECT the underlying bot row
directly (resolve_site_key's SECURITY DEFINER bypass does not leak into
ordinary rag_app queries against `bots`).
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from tests.rls.helpers import seed_tenant


async def test_resolve_site_key_returns_tenant_and_bot(test_engine: AsyncEngine) -> None:
    tenant = await seed_tenant("Resolve Tenant", "resolve@example.com")

    async with test_engine.connect() as conn:
        row = (
            await conn.execute(
                text("SELECT tenant_id, bot_id, status FROM resolve_site_key(:key)"),
                {"key": tenant.bot_site_key},
            )
        ).one()

    assert row.tenant_id == tenant.tenant_id
    assert row.bot_id == tenant.bot_id
    assert row.status == "draft"


async def test_resolve_site_key_unknown_key_returns_nothing(test_engine: AsyncEngine) -> None:
    async with test_engine.connect() as conn:
        rows = (
            await conn.execute(
                text("SELECT * FROM resolve_site_key(:key)"), {"key": "pk_does_not_exist"}
            )
        ).all()
    assert rows == []


async def test_rag_app_cannot_select_bot_directly(test_engine: AsyncEngine) -> None:
    tenant = await seed_tenant("Resolve Direct Tenant", "resolve-direct@example.com")

    async with test_engine.connect() as conn:
        rows = (
            await conn.execute(
                text("SELECT * FROM bots WHERE site_key = :key"), {"key": tenant.bot_site_key}
            )
        ).all()
    assert rows == []
