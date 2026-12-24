"""0003_rls_policies

Day 2: Row-Level Security. Two helper functions read the session's tenant/user
context (set via app.core.tenancy.tenant_session / user_session, never a plain
session-level SET), then every tenant-owned table gets ENABLE + FORCE ROW LEVEL
SECURITY and a `tenant_id = app_current_tenant()` policy. Missing context means
app_current_tenant() returns NULL, which matches no rows - fail closed.

tenants and memberships get bespoke policies (see inline comments) instead of the
blanket one, because tenants has no tenant_id column of its own and memberships
needs to be visible to a user who isn't yet "in" a tenant context (e.g. listing
their own tenants). These two policies reference each other's tables but only in
one direction (tenants -> memberships, never the reverse), so there is no
recursion - see the note above the tenants policy.

resolve_site_key() is the one deliberate, narrow exception to all of the above:
the public chat widget calls it before any tenant/user context exists, so it must
see across all tenants to find the right one. See the note above it for how that
is reconciled with bots' own FORCE ROW LEVEL SECURITY.

Revision ID: 0003_rls_policies
Revises: 0002_core_schema
Create Date: 2026-12-24

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_rls_policies"
down_revision: Union[str, None] = "0002_core_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Every table whose only tenant scoping is the blanket
# `tenant_id = app_current_tenant()` policy. tenants and memberships are handled
# separately below because they need different USING/WITH CHECK clauses.
_STANDARD_TENANT_TABLES = (
    "subscriptions",
    "knowledge_bases",
    "bots",
    "sources",
    "ingestion_jobs",
    "documents",
    "chunks",
)


def upgrade() -> None:
    op.execute(
        """
        CREATE FUNCTION app_current_tenant() RETURNS uuid
        LANGUAGE sql STABLE
        AS $$
            SELECT NULLIF(current_setting('app.tenant_id', true), '')::uuid
        $$;

        CREATE FUNCTION app_current_user() RETURNS uuid
        LANGUAGE sql STABLE
        AS $$
            SELECT NULLIF(current_setting('app.user_id', true), '')::uuid
        $$;

        REVOKE ALL ON FUNCTION app_current_tenant() FROM PUBLIC;
        REVOKE ALL ON FUNCTION app_current_user() FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION app_current_tenant() TO rag_app;
        GRANT EXECUTE ON FUNCTION app_current_user() TO rag_app;
        """
    )

    for table in _STANDARD_TENANT_TABLES:
        op.execute(
            f"""
            ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
            ALTER TABLE {table} FORCE ROW LEVEL SECURITY;
            CREATE POLICY tenant_isolation ON {table}
                FOR ALL
                USING (tenant_id = app_current_tenant())
                WITH CHECK (tenant_id = app_current_tenant());
            """
        )

    # memberships: visible if either it's one of the current tenant's rows, OR it's
    # the current user's own membership row (needed so a user can discover which
    # tenants they belong to before any tenant context is set - see user_session).
    # This policy does NOT reference tenants, so tenants -> memberships below is
    # one-directional: no recursive policy evaluation.
    op.execute(
        """
        ALTER TABLE memberships ENABLE ROW LEVEL SECURITY;
        ALTER TABLE memberships FORCE ROW LEVEL SECURITY;
        CREATE POLICY memberships_isolation ON memberships
            FOR ALL
            USING (tenant_id = app_current_tenant() OR user_id = app_current_user())
            WITH CHECK (tenant_id = app_current_tenant());
        """
    )

    # tenants: has no tenant_id column (its own id IS the tenant id). Visible if
    # it's the current tenant, OR the current user has a membership row in it.
    # The subquery against memberships is itself subject to memberships' own RLS
    # policy above, which does not reference tenants - so evaluating this policy
    # triggers at most one hop (tenants -> memberships) and never cycles back.
    op.execute(
        """
        ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
        ALTER TABLE tenants FORCE ROW LEVEL SECURITY;
        CREATE POLICY tenants_isolation ON tenants
            FOR ALL
            USING (
                id = app_current_tenant()
                OR id IN (SELECT tenant_id FROM memberships WHERE user_id = app_current_user())
            )
            WITH CHECK (id = app_current_tenant());
        """
    )

    # resolve_site_key(): the public widget's only way to turn a site_key into a
    # tenant_id/bot_id/status before any tenant context exists. SECURITY DEFINER
    # functions run as their owner (rag_owner); bots has FORCE ROW LEVEL SECURITY,
    # which (unlike plain ENABLE) applies even to the table's owner, so without
    # BYPASSRLS this function would see zero rows for every site_key, always.
    # rag_owner is granted BYPASSRLS at cluster bootstrap time (see
    # infra/postgres/init/01_roles.sh) specifically to make this one narrow,
    # structurally-limited (TABLE(tenant_id, bot_id, status) only) read path work -
    # it cannot be done here because rag_owner lacks CREATEROLE and so cannot ALTER
    # its own attributes; it is never used by the app/worker at runtime (see
    # MIGRATION_DATABASE_URL in app/core/config.py), so this does not weaken tenant
    # isolation for rag_app, which is what every required test actually runs as.
    op.execute(
        """
        CREATE FUNCTION resolve_site_key(p_site_key text)
        RETURNS TABLE(tenant_id uuid, bot_id uuid, status text)
        LANGUAGE sql
        SECURITY DEFINER
        SET search_path = pg_catalog, public
        AS $$
            SELECT b.tenant_id, b.id, b.status
            FROM bots b
            WHERE b.site_key = p_site_key
        $$;

        REVOKE ALL ON FUNCTION resolve_site_key(text) FROM PUBLIC;
        GRANT EXECUTE ON FUNCTION resolve_site_key(text) TO rag_app;
        """
    )


def downgrade() -> None:
    op.execute("DROP FUNCTION IF EXISTS resolve_site_key(text);")
    op.execute(
        """
        DROP POLICY IF EXISTS tenants_isolation ON tenants;
        ALTER TABLE tenants NO FORCE ROW LEVEL SECURITY;
        ALTER TABLE tenants DISABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS memberships_isolation ON memberships;
        ALTER TABLE memberships NO FORCE ROW LEVEL SECURITY;
        ALTER TABLE memberships DISABLE ROW LEVEL SECURITY;
        """
    )
    for table in _STANDARD_TENANT_TABLES:
        op.execute(
            f"""
            DROP POLICY IF EXISTS tenant_isolation ON {table};
            ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY;
            ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;
            """
        )
    op.execute(
        """
        DROP FUNCTION IF EXISTS app_current_user();
        DROP FUNCTION IF EXISTS app_current_tenant();
        """
    )
