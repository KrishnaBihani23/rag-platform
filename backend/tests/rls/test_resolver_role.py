"""Part 0.1: rag_resolver is confined to 4 columns of one table.

resolve_site_key() runs as rag_resolver (SECURITY DEFINER). These tests assert
the privilege ceiling around that role directly from the catalog, so widening
it later - a table-wide GRANT, a second table, a non-SELECT privilege - fails
here rather than silently handing a cross-tenant reader more reach.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

_ALLOWED_BOT_COLUMNS = {"id", "tenant_id", "site_key", "status"}


async def test_resolver_can_only_read_four_bot_columns(test_engine: AsyncEngine) -> None:
    """Asked via has_column_privilege() rather than information_schema: that view
    only shows grants the querying role is party to, and these tests connect as
    rag_app, which is party to none of rag_resolver's."""
    async with test_engine.connect() as conn:
        columns = (
            (
                await conn.execute(
                    text(
                        "SELECT attname FROM pg_attribute "
                        "WHERE attrelid = 'public.bots'::regclass "
                        "AND attnum > 0 AND NOT attisdropped"
                    )
                )
            )
            .scalars()
            .all()
        )

        readable = set()
        for column in columns:
            allowed = (
                await conn.execute(
                    text("SELECT has_column_privilege('rag_resolver', 'bots', :col, 'SELECT')"),
                    {"col": column},
                )
            ).scalar_one()
            if allowed:
                readable.add(column)

    assert readable == _ALLOWED_BOT_COLUMNS, f"unexpected readable columns on bots: {readable}"


async def test_resolver_has_no_table_wide_or_write_privileges(test_engine: AsyncEngine) -> None:
    """Not even on bots: the column grant is the ceiling, so a SELECT * - or any
    write - must be refused."""
    async with test_engine.connect() as conn:
        tables = (
            (
                await conn.execute(
                    text(
                        "SELECT c.relname FROM pg_class c "
                        "JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = 'public' AND c.relkind = 'r' ORDER BY c.relname"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert tables, "expected tables in public"

        offenders = []
        for table in tables:
            for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
                granted = (
                    await conn.execute(
                        text("SELECT has_table_privilege('rag_resolver', :tbl, :priv)"),
                        {"tbl": f"public.{table}", "priv": privilege},
                    )
                ).scalar_one()
                if granted:
                    offenders.append(f"{table}:{privilege}")

    assert not offenders, f"rag_resolver holds table-wide privileges: {offenders}"


async def test_resolver_cannot_read_any_other_table(test_engine: AsyncEngine) -> None:
    """Column-level reach, table by table: bots is the only one it can touch."""
    async with test_engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT c.relname, a.attname
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    JOIN pg_attribute a ON a.attrelid = c.oid
                    WHERE n.nspname = 'public' AND c.relkind = 'r'
                      AND a.attnum > 0 AND NOT a.attisdropped
                      AND c.relname <> 'bots'
                    """
                )
            )
        ).all()

        leaks = []
        for table, column in rows:
            granted = (
                await conn.execute(
                    text("SELECT has_column_privilege('rag_resolver', :tbl, :col, 'SELECT')"),
                    {"tbl": f"public.{table}", "col": column},
                )
            ).scalar_one()
            if granted:
                leaks.append(f"{table}.{column}")

    assert not leaks, f"rag_resolver can read columns outside bots: {leaks}"


async def test_resolver_policy_is_select_only_on_bots(test_engine: AsyncEngine) -> None:
    async with test_engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT tablename, cmd, roles::text FROM pg_policies "
                    "WHERE schemaname = 'public' AND policyname = 'bots_site_key_resolver'"
                )
            )
        ).all()

    assert len(rows) == 1, "expected exactly one bots_site_key_resolver policy"
    tablename, cmd, roles = rows[0]
    assert tablename == "bots"
    assert cmd == "SELECT", f"resolver policy must be SELECT-only, got {cmd}"
    assert roles == "{rag_resolver}", f"resolver policy must target rag_resolver only, got {roles}"


async def test_resolver_cannot_create_objects_in_public_schema(test_engine: AsyncEngine) -> None:
    """Migration 0004 grants CREATE on `public` only long enough to transfer
    function ownership, then revokes it in the same transaction. A role that kept
    CREATE could add its own objects to the schema it reads from."""
    async with test_engine.connect() as conn:
        has_create = (
            await conn.execute(
                text("SELECT has_schema_privilege('rag_resolver', 'public', 'CREATE')")
            )
        ).scalar_one()
        has_usage = (
            await conn.execute(
                text("SELECT has_schema_privilege('rag_resolver', 'public', 'USAGE')")
            )
        ).scalar_one()

    assert has_create is False, "rag_resolver must not retain CREATE on schema public"
    assert has_usage is True, "rag_resolver needs USAGE to reach bots"
