"""Test group 4: the evaluation tables are tenant-owned like everything else.

An eval dataset is a description of a customer's knowledge base - its questions
name their courses and its reference answers quote their fees - and a result holds
the answers their bot gave. None of that is less sensitive than the conversations
it is derived from, so it gets the same protection.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.tenancy import tenant_session
from app.modules.evaluation.models import EvalDataset, EvalItem, EvalResult, EvalRun

EVAL_TABLES = ("eval_datasets", "eval_items", "eval_runs", "eval_results")


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine, None]:
    created = create_async_engine(os.environ["TEST_DATABASE_URL"])
    yield created
    await created.dispose()


async def test_the_eval_tables_have_rls_enabled_and_forced(engine: AsyncEngine) -> None:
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
                {"names": list(EVAL_TABLES)},
            )
        ).all()

    found = {row[0] for row in rows}
    assert found == set(EVAL_TABLES), f"missing tables: {set(EVAL_TABLES) - found}"

    for name, rowsecurity, forced, policies in rows:
        assert rowsecurity, f"{name} does not have RLS enabled"
        # FORCE matters: without it the table's owner bypasses every policy, and
        # migrations run as the owner.
        assert forced, f"{name} does not have RLS forced"
        assert policies >= 1, f"{name} has RLS on but no policy, so it denies everything"


async def test_every_eval_table_is_keyed_on_tenant_with_a_composite_unique(
    engine: AsyncEngine,
) -> None:
    """A composite FK can only point at a UNIQUE (id, tenant_id), and that pairing
    is what stops a row referencing a parent in another tenant."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT c.conrelid::regclass::text AS tbl,
                           (SELECT array_agg(a.attname ORDER BY a.attname)
                              FROM unnest(c.conkey) AS k(attnum)
                              JOIN pg_attribute a
                                ON a.attrelid = c.conrelid AND a.attnum = k.attnum)
                    FROM pg_constraint c
                    WHERE c.contype = 'u' AND c.conrelid::regclass::text = ANY(:names)
                    """
                ),
                {"names": list(EVAL_TABLES)},
            )
        ).all()

    keyed = {table for table, columns in rows if columns == ["id", "tenant_id"]}
    missing = set(EVAL_TABLES) - keyed
    assert not missing, f"no UNIQUE (id, tenant_id) on: {sorted(missing)}"


@pytest.mark.db
async def test_another_tenants_eval_data_is_invisible(owner: dict[str, Any]) -> None:
    """Tenant A builds a dataset, a run and a result; tenant B sees none of it."""
    from app.modules.tenants.services import create_tenant_with_defaults

    tenant_a = UUID(owner["tenant_id"])
    other = await create_tenant_with_defaults(
        name="Nosy Institute", owner_email="nosy-eval@example.com"
    )
    tenant_b = other.tenant_id

    async with tenant_session(tenant_a) as session:
        dataset = EvalDataset(
            tenant_id=tenant_a,
            kb_id=UUID(owner["kb_id"]),
            name="A's questions",
            origin="generated",
        )
        session.add(dataset)
        await session.flush()

        item = EvalItem(
            tenant_id=tenant_a,
            dataset_id=dataset.id,
            question="What is the fee for Full Stack Java?",
            reference_answer="45000 rupees.",
            kind="answerable",
            language="en",
            ref_quote="costs 45000 rupees",
            approved=True,
            origin="generated",
        )
        session.add(item)

        run = EvalRun(
            tenant_id=tenant_a,
            dataset_id=dataset.id,
            label="baseline",
            config={},
            status="succeeded",
            metrics={"reranked.hit@5": 1.0},
        )
        session.add(run)
        await session.flush()

        session.add(
            EvalResult(
                tenant_id=tenant_a,
                run_id=run.id,
                item_id=item.id,
                answer="The fee is 45000 rupees [1].",
                answer_status="answered",
                retrieved=[],
                metrics={},
            )
        )
        await session.flush()

    async with tenant_session(tenant_b) as session:
        assert (await session.execute(select(EvalDataset))).scalars().all() == []
        assert (await session.execute(select(EvalItem))).scalars().all() == []
        assert (await session.execute(select(EvalRun))).scalars().all() == []
        assert (await session.execute(select(EvalResult))).scalars().all() == []

    # And A still sees its own, so the test is about isolation rather than about
    # nothing having been written.
    async with tenant_session(tenant_a) as session:
        assert len((await session.execute(select(EvalItem))).scalars().all()) == 1
