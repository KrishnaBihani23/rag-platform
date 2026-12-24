"""Part 0.2: the membership branch of the tenants/memberships policies is
SELECT-only.

Before the split, both tables had one FOR ALL policy whose USING clause said
"... OR I am a member / OR it is my row". USING also governs UPDATE and DELETE,
so a user with no tenant context could delete or rewrite rows in any tenant they
merely belonged to. These tests pin the fix: reads still work through
membership, writes do not.
"""

from __future__ import annotations

from sqlalchemy import text

from app.core.tenancy import tenant_session, user_session
from tests.rls.helpers import seed_tenant


async def test_member_can_select_but_not_write_tenant_without_tenant_context() -> None:
    tenant_b = await seed_tenant("Policy Split Tenant B", "policy-split-b@example.com")

    async with user_session(tenant_b.user_id) as session:
        visible = (
            await session.execute(
                text("SELECT count(*) FROM tenants WHERE id = :tid"),
                {"tid": str(tenant_b.tenant_id)},
            )
        ).scalar_one()
        assert visible == 1, "member should still be able to SELECT their tenant"

        updated = await session.execute(
            text("UPDATE tenants SET name = 'hijacked' WHERE id = :tid"),
            {"tid": str(tenant_b.tenant_id)},
        )
        assert updated.rowcount == 0, "UPDATE must not reach a tenant via the membership branch"

        deleted = await session.execute(
            text("DELETE FROM tenants WHERE id = :tid"), {"tid": str(tenant_b.tenant_id)}
        )
        assert deleted.rowcount == 0, "DELETE must not reach a tenant via the membership branch"


async def test_member_cannot_write_own_membership_row_without_tenant_context() -> None:
    tenant_b = await seed_tenant("Policy Split Memberships", "policy-split-m@example.com")

    async with user_session(tenant_b.user_id) as session:
        visible = (
            await session.execute(
                text("SELECT count(*) FROM memberships WHERE user_id = :uid"),
                {"uid": str(tenant_b.user_id)},
            )
        ).scalar_one()
        assert visible == 1, "member should still be able to SELECT their own membership"

        updated = await session.execute(
            text("UPDATE memberships SET role = 'owner' WHERE user_id = :uid"),
            {"uid": str(tenant_b.user_id)},
        )
        assert updated.rowcount == 0, "UPDATE must not reach a membership via the own-row branch"

        deleted = await session.execute(
            text("DELETE FROM memberships WHERE user_id = :uid"), {"uid": str(tenant_b.user_id)}
        )
        assert deleted.rowcount == 0, "DELETE must not reach a membership via the own-row branch"


async def test_user_in_tenant_a_cannot_touch_their_membership_in_tenant_b() -> None:
    """The user belongs to both A and B. Acting in A's context (with user_id set,
    so the own-row branch is live), their B membership must be read-only."""
    shared_email = "policy-split-dual@example.com"
    tenant_a = await seed_tenant("Policy Split Dual A", shared_email)
    tenant_b = await seed_tenant("Policy Split Dual B", shared_email)
    assert tenant_a.user_id == tenant_b.user_id, "both tenants should share one app_user"

    async with tenant_session(tenant_a.tenant_id, tenant_a.user_id) as session:
        updated = await session.execute(
            text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :tid"),
            {"tid": str(tenant_b.tenant_id)},
        )
        assert updated.rowcount == 0, "must not update a membership row in another tenant"

        deleted = await session.execute(
            text("DELETE FROM memberships WHERE tenant_id = :tid"),
            {"tid": str(tenant_b.tenant_id)},
        )
        assert deleted.rowcount == 0, "must not delete a membership row in another tenant"
