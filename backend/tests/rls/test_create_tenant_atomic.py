"""Required test 10: create_tenant_with_defaults is atomic.

All 6 rows (app_user, tenant, membership, subscription, knowledge_base, bot)
are created in one transaction. Forcing an error partway through (after 4 of
the 6 rows have already been flushed to Postgres, just not committed) must
leave nothing behind - everything rolls back, not just the rows that didn't
make it to the failure point.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine

import app.modules.tenants.services as services_module
from app.modules.auth.models import AppUser
from app.modules.tenants.services import create_tenant_with_defaults


async def test_atomic_success_creates_all_six_rows(test_engine: AsyncEngine) -> None:
    result = await create_tenant_with_defaults("Atomic Tenant", "atomic@example.com")

    async with test_engine.connect() as conn, conn.begin():
        await conn.execute(
            text("SELECT set_config('app.tenant_id', :tid, true)"),
            {"tid": str(result.tenant_id)},
        )
        counts = {
            "tenants": (await conn.execute(text("SELECT count(*) FROM tenants"))).scalar_one(),
            "memberships": (
                await conn.execute(text("SELECT count(*) FROM memberships"))
            ).scalar_one(),
            "subscriptions": (
                await conn.execute(text("SELECT count(*) FROM subscriptions"))
            ).scalar_one(),
            "knowledge_bases": (
                await conn.execute(text("SELECT count(*) FROM knowledge_bases"))
            ).scalar_one(),
            "bots": (await conn.execute(text("SELECT count(*) FROM bots"))).scalar_one(),
        }
    assert all(count == 1 for count in counts.values()), counts


async def test_failure_midway_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, test_engine: AsyncEngine
) -> None:
    def _boom(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("simulated failure after app_user/tenant/membership/subscription/kb")

    # bot creation (the 6th and last row) calls secrets.token_urlsafe for site_key -
    # by then, app_user/tenant/membership/subscription/knowledge_base have all been
    # flushed (sent to Postgres) but not committed, inside the one transaction
    # tenant_session opened.
    monkeypatch.setattr(services_module.secrets, "token_urlsafe", _boom)

    owner_email = "atomic-failure@example.com"
    with pytest.raises(RuntimeError, match="simulated failure"):
        await create_tenant_with_defaults("Atomic Failure Tenant", owner_email)

    async with test_engine.connect() as conn:
        user_count = (await conn.execute(select(AppUser).where(AppUser.email == owner_email))).all()
        assert user_count == [], "app_user row survived a rolled-back transaction"

        tenant_count = (
            await conn.execute(
                text("SELECT count(*) FROM tenants WHERE name = :n"),
                {"n": "Atomic Failure Tenant"},
            )
        ).scalar_one()
        assert tenant_count == 0, "tenant row survived a rolled-back transaction"
