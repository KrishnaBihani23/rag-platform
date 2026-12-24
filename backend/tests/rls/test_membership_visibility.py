"""Required test 7: memberships/tenants visibility via user_session.

A user who is a member of tenant A only can list tenant A only - never B -
even with no tenant_id set, via the tenants/memberships USING clauses'
membership lookup (see 0003_rls_policies).
"""

from __future__ import annotations

from sqlalchemy import select

from app.core.tenancy import user_session
from app.modules.tenants.models import Tenant
from tests.rls.helpers import seed_tenant


async def test_user_session_lists_only_their_own_tenant() -> None:
    tenant_a = await seed_tenant("Membership Tenant A", "member-a@example.com")
    await seed_tenant("Membership Tenant B", "member-b@example.com")

    async with user_session(tenant_a.user_id) as session:
        tenant_ids = {t for (t,) in (await session.execute(select(Tenant.id))).all()}

    assert tenant_ids == {tenant_a.tenant_id}
