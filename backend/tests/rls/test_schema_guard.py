"""Required test 1: RLS coverage (schema guard).

Every table in `public`, except an explicit allowlist, must have
relrowsecurity, relforcerowsecurity, and at least one policy. This is a
forward-looking guard: a future table that forgets RLS fails this test
immediately, rather than silently leaking data across tenants.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

# The only tables allowed to have no RLS: the GLOBAL tables (no tenant_id - plans
# is shared catalog data; app_users, user_sessions and email_verification_tokens
# all belong to a user who may span many tenants, and the session is what
# establishes tenant context in the first place) plus Alembic's bookkeeping table.
# Access to these is enforced in application code, not by policy.
_RLS_ALLOWLIST = frozenset(
    {
        "plans",
        "app_users",
        "user_sessions",
        "email_verification_tokens",
        "alembic_version",
    }
)

_QUERY = text(
    """
    SELECT
        c.relname,
        c.relrowsecurity,
        c.relforcerowsecurity,
        (
            SELECT count(*)
            FROM pg_policies p
            WHERE p.schemaname = 'public' AND p.tablename = c.relname
        ) AS policy_count
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public' AND c.relkind = 'r'
    ORDER BY c.relname
    """
)


async def test_every_table_has_rls_or_is_allowlisted(test_engine: AsyncEngine) -> None:
    async with test_engine.connect() as conn:
        rows = (await conn.execute(_QUERY)).all()

    assert rows, "expected at least one table in public - did migrations run?"

    failures: list[str] = []
    for relname, rowsecurity, force_rowsecurity, policy_count in rows:
        if relname in _RLS_ALLOWLIST:
            continue
        if not (rowsecurity and force_rowsecurity and policy_count >= 1):
            failures.append(
                f"{relname}: relrowsecurity={rowsecurity} "
                f"relforcerowsecurity={force_rowsecurity} policies={policy_count}"
            )

    assert not failures, "tables missing RLS and not in the allowlist:\n" + "\n".join(failures)


async def test_allowlisted_tables_actually_exist(test_engine: AsyncEngine) -> None:
    """Guards against the allowlist silently drifting out of date (e.g. a typo,
    or a table renamed without updating this test)."""
    async with test_engine.connect() as conn:
        existing = {
            row[0]
            for row in (
                await conn.execute(
                    text(
                        "SELECT relname FROM pg_class c "
                        "JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = 'public' AND c.relkind = 'r'"
                    )
                )
            ).all()
        }
    assert existing >= _RLS_ALLOWLIST


# --- Part 0.1 guards: privileged roles and SECURITY DEFINER ownership --------

# The only role allowed to own a SECURITY DEFINER function. Such a function runs
# with its owner's privileges, so an unreviewed owner (especially one that owns
# the tables, like rag_owner) is a standing tenant-isolation bypass.
_SECURITY_DEFINER_OWNER_ALLOWLIST = frozenset({"rag_resolver"})


async def test_no_application_role_can_bypass_rls(test_engine: AsyncEngine) -> None:
    """Only the cluster superuser may have rolbypassrls. Any application role with
    it would skip every tenant policy on every statement it ever runs."""
    async with test_engine.connect() as conn:
        offenders = (
            (
                await conn.execute(
                    text(
                        "SELECT rolname FROM pg_roles "
                        "WHERE rolbypassrls AND NOT rolsuper ORDER BY rolname"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert list(offenders) == [], f"non-superuser roles with BYPASSRLS: {list(offenders)}"


async def test_security_definer_functions_have_allowlisted_owners(
    test_engine: AsyncEngine,
) -> None:
    async with test_engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT p.proname, r.rolname
                    FROM pg_proc p
                    JOIN pg_namespace n ON n.oid = p.pronamespace
                    JOIN pg_roles r ON r.oid = p.proowner
                    WHERE n.nspname = 'public' AND p.prosecdef
                    ORDER BY p.proname
                    """
                )
            )
        ).all()

    assert rows, "expected at least resolve_site_key to be SECURITY DEFINER"
    offenders = [
        f"{proname} owned by {rolname}"
        for proname, rolname in rows
        if rolname not in _SECURITY_DEFINER_OWNER_ALLOWLIST
    ]
    assert not offenders, "SECURITY DEFINER functions with non-allowlisted owners: " + str(
        offenders
    )
