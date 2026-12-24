"""0004_security_hardening

Two hardening changes to Day 2's RLS setup.

1. resolve_site_key() no longer relies on rag_owner holding BYPASSRLS. That
   attribute was far too broad: it applied to every statement rag_owner ever
   ran, so any future SECURITY DEFINER function owned by it would silently skip
   tenant isolation. Ownership of the function moves to `rag_resolver`
   (NOLOGIN, NOBYPASSRLS, created in infra/postgres/init/01_roles.sh), which
   reaches `bots` only through a column-level SELECT grant on 4 columns and one
   narrow SELECT-only policy. rag_owner is reverted to NOBYPASSRLS by the init
   script.

2. The FOR ALL policies on tenants/memberships are split per command. The old
   USING clause ("... OR I am a member / OR it is my row") also governed
   UPDATE and DELETE, which meant a user could modify or delete rows in any
   tenant they were merely a member of, with no tenant context set. Only the
   SELECT policies keep the membership branch now; INSERT/UPDATE/DELETE are
   restricted to the active tenant context.

Revision ID: 0004_security_hardening
Revises: 0003_rls_policies
Create Date: 2026-12-24

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_security_hardening"
down_revision: Union[str, None] = "0003_rls_policies"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # --- 1. Least-privilege owner for resolve_site_key() ----------------------
    # Only these 4 columns, and only SELECT: the function's return type
    # (tenant_id, bot_id, status) cannot widen without also widening this grant.
    # Note there is deliberately no table-wide GRANT here - a column-level grant
    # is the privilege ceiling, and the policy below is the row ceiling.
    op.execute(
        """
        GRANT USAGE ON SCHEMA public TO rag_resolver;
        GRANT SELECT (id, tenant_id, site_key, status) ON bots TO rag_resolver;

        CREATE POLICY bots_site_key_resolver ON bots
            FOR SELECT
            TO rag_resolver
            USING (true);

        -- Postgres requires a function's incoming owner to hold CREATE on the
        -- function's schema at the moment of the transfer. Granted and revoked in
        -- the same transaction so rag_resolver never actually retains the ability
        -- to create objects: ownership survives the REVOKE, the privilege does not.
        GRANT CREATE ON SCHEMA public TO rag_resolver;
        ALTER FUNCTION resolve_site_key(text) OWNER TO rag_resolver;
        REVOKE CREATE ON SCHEMA public FROM rag_resolver;

        REVOKE ALL ON FUNCTION resolve_site_key(text) FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION resolve_site_key(text) TO rag_app;
        """
    )

    # --- 2. Split the wide tenants/memberships policies -----------------------
    # tenants: the membership branch is SELECT-only. Writes require the row to be
    # the active tenant context itself.
    op.execute(
        """
        DROP POLICY tenants_isolation ON tenants;

        CREATE POLICY tenants_select ON tenants
            FOR SELECT
            USING (
                id = app_current_tenant()
                OR id IN (SELECT tenant_id FROM memberships WHERE user_id = app_current_user())
            );

        CREATE POLICY tenants_insert ON tenants
            FOR INSERT
            WITH CHECK (id = app_current_tenant());

        CREATE POLICY tenants_update ON tenants
            FOR UPDATE
            USING (id = app_current_tenant())
            WITH CHECK (id = app_current_tenant());

        CREATE POLICY tenants_delete ON tenants
            FOR DELETE
            USING (id = app_current_tenant());
        """
    )

    # memberships: likewise - "it is my own membership row" lets a user discover
    # which tenants they belong to, but never edit or delete the row.
    op.execute(
        """
        DROP POLICY memberships_isolation ON memberships;

        CREATE POLICY memberships_select ON memberships
            FOR SELECT
            USING (tenant_id = app_current_tenant() OR user_id = app_current_user());

        CREATE POLICY memberships_insert ON memberships
            FOR INSERT
            WITH CHECK (tenant_id = app_current_tenant());

        CREATE POLICY memberships_update ON memberships
            FOR UPDATE
            USING (tenant_id = app_current_tenant())
            WITH CHECK (tenant_id = app_current_tenant());

        CREATE POLICY memberships_delete ON memberships
            FOR DELETE
            USING (tenant_id = app_current_tenant());
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP POLICY IF EXISTS memberships_delete ON memberships;
        DROP POLICY IF EXISTS memberships_update ON memberships;
        DROP POLICY IF EXISTS memberships_insert ON memberships;
        DROP POLICY IF EXISTS memberships_select ON memberships;
        CREATE POLICY memberships_isolation ON memberships
            FOR ALL
            USING (tenant_id = app_current_tenant() OR user_id = app_current_user())
            WITH CHECK (tenant_id = app_current_tenant());

        DROP POLICY IF EXISTS tenants_delete ON tenants;
        DROP POLICY IF EXISTS tenants_update ON tenants;
        DROP POLICY IF EXISTS tenants_insert ON tenants;
        DROP POLICY IF EXISTS tenants_select ON tenants;
        CREATE POLICY tenants_isolation ON tenants
            FOR ALL
            USING (
                id = app_current_tenant()
                OR id IN (SELECT tenant_id FROM memberships WHERE user_id = app_current_user())
            )
            WITH CHECK (id = app_current_tenant());
        """
    )
    op.execute(
        """
        GRANT CREATE ON SCHEMA public TO rag_owner;
        ALTER FUNCTION resolve_site_key(text) OWNER TO rag_owner;
        DROP POLICY IF EXISTS bots_site_key_resolver ON bots;
        REVOKE SELECT (id, tenant_id, site_key, status) ON bots FROM rag_resolver;
        REVOKE USAGE ON SCHEMA public FROM rag_resolver;
        """
    )
