"""Required test 6: no leakage across transactions on a pooled connection.

set_config(..., true) is transaction-local, so even when the physical
connection is reused (pool size 1 forces this), a new transaction that never
sets app.tenant_id must see nothing - the GUC does not survive past COMMIT.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from tests.rls.helpers import seed_tenant


async def test_context_does_not_survive_past_transaction_on_same_connection(
    test_database_url: str,
) -> None:
    tenant = await seed_tenant("Pool Leakage Tenant", "pool-leakage@example.com")

    engine = create_async_engine(test_database_url, pool_size=1, max_overflow=0)
    try:
        async with engine.connect() as conn, conn.begin():
            await conn.execute(
                text(
                    "SELECT set_config('app.tenant_id', :tid, true), "
                    "set_config('app.user_id', '', true)"
                ),
                {"tid": str(tenant.tenant_id)},
            )
            visible = (await conn.execute(text("SELECT count(*) FROM tenants"))).scalar_one()
            assert visible == 1, "sanity check: context should see tenant A's own row"
            # Transaction above committed; connection is released back to the
            # pool (size 1), so the next checkout below reuses the SAME socket.

        async with engine.connect() as conn:
            # Deliberately no set_config call: a fresh transaction, no context.
            leaked = (await conn.execute(text("SELECT count(*) FROM tenants"))).scalar_one()
            assert leaked == 0, "tenant context leaked across transactions on a reused connection"
    finally:
        await engine.dispose()
