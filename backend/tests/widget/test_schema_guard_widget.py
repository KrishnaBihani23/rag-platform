"""Test group 11: the widget's tables carry the same protections as every other
tenant-owned table.

tests/rls/test_schema_guard.py already fails if ANY table lacks RLS; this is the
specific, readable version for the tables the widget added. `leads` holds
visitors' personal details, so it matters most.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

WIDGET_TABLES = ("leads", "widget_session_events")


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine, None]:
    created = create_async_engine(os.environ["TEST_DATABASE_URL"])
    yield created
    await created.dispose()


async def test_the_widget_tables_have_rls_enabled_and_forced(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity,
                           (SELECT count(*) FROM pg_policies p
                            WHERE p.schemaname = 'public' AND p.tablename = c.relname)
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = 'public' AND c.relname = ANY(:names)
                    ORDER BY c.relname
                    """
                ),
                {"names": list(WIDGET_TABLES)},
            )
        ).all()

    found = {row[0] for row in rows}
    assert found == set(WIDGET_TABLES), f"missing tables: {set(WIDGET_TABLES) - found}"
    for name, rowsecurity, forced, policies in rows:
        assert rowsecurity, f"{name}: RLS is not enabled"
        assert forced, f"{name}: RLS is not FORCED (the table owner would bypass it)"
        assert policies >= 1, f"{name}: no policy"


async def test_the_widget_tables_are_tenant_scoped_by_a_composite_foreign_key(
    engine: AsyncEngine,
) -> None:
    """Each row's bot must belong to the SAME tenant: (tenant_id, bot_id) -> bots."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT conrelid::regclass::text, array_length(conkey, 1)
                    FROM pg_constraint
                    WHERE contype = 'f' AND confrelid = 'bots'::regclass
                      AND conrelid::regclass::text = ANY(:names)
                    """
                ),
                {"names": list(WIDGET_TABLES)},
            )
        ).all()
    by_table = {r[0]: r[1] for r in rows}
    for table in WIDGET_TABLES:
        assert by_table.get(table) == 2, f"{table}: bot foreign key is not (tenant_id, bot_id)"
