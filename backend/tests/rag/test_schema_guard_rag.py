"""Test group 9: the three new tables carry the same protections as every other
tenant-owned table.

tests/rls/test_schema_guard.py already fails if ANY table in public lacks RLS, so
this is the specific, readable version of that: it names the tables and says what
is expected of them.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

RAG_TABLES = ("conversations", "messages", "message_sources")


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine, None]:
    created = create_async_engine(os.environ["TEST_DATABASE_URL"])
    yield created
    await created.dispose()


async def test_the_rag_tables_have_rls_enabled_and_forced(engine: AsyncEngine) -> None:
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
                {"names": list(RAG_TABLES)},
            )
        ).all()

    found = {row[0] for row in rows}
    assert found == set(RAG_TABLES), f"missing tables: {set(RAG_TABLES) - found}"

    for name, rowsecurity, forced, policies in rows:
        # FORCE matters specifically: rag_owner owns these tables and would
        # otherwise be exempt from the policy it just created.
        assert rowsecurity, f"{name} does not have RLS enabled"
        assert forced, f"{name} does not FORCE RLS, so the table owner bypasses it"
        assert policies >= 1, f"{name} has no policy"


async def test_the_rag_tables_are_not_on_the_rls_allowlist() -> None:
    """A tenant-owned table must never be allowlisted as global."""
    from tests.rls.test_schema_guard import _RLS_ALLOWLIST

    for table in RAG_TABLES:
        assert table not in _RLS_ALLOWLIST


async def test_message_sources_has_no_foreign_key_to_chunks(engine: AsyncEngine) -> None:
    """Deliberate: deleting a document must not break the record of what the bot
    already said, which is why the title and url are snapshotted instead."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT a.attname
                    FROM pg_constraint con
                    JOIN pg_class rel ON rel.oid = con.conrelid
                    JOIN unnest(con.conkey) AS k(attnum) ON true
                    JOIN pg_attribute a ON a.attrelid = rel.oid AND a.attnum = k.attnum
                    WHERE rel.relname = 'message_sources' AND con.contype = 'f'
                    """
                )
            )
        ).all()
    referencing = {row[0] for row in rows}
    assert "chunk_id" not in referencing
    assert "document_id" not in referencing
    # The message link IS a composite FK, because history belongs to its message.
    assert {"message_id", "tenant_id"} <= referencing
