"""Required test 1: RLS coverage (schema guard).

Every table in `public`, except an explicit allowlist, must have
relrowsecurity, relforcerowsecurity, and at least one policy. This is a
forward-looking guard: a future table that forgets RLS fails this test
immediately, rather than silently leaking data across tenants.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

# The only tables allowed to have no RLS: the two GLOBAL tables (no tenant_id -
# plans is shared catalog data, app_users can belong to many tenants) and
# Alembic's own bookkeeping table.
_RLS_ALLOWLIST = frozenset({"plans", "app_users", "alembic_version"})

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
