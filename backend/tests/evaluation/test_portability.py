"""An approved eval dataset survives `reset-db`.

It is the most expensive artefact in the repository per unit of effort - model-
generated questions, human approval one item at a time, reference quotes that are
what make every retrieval metric mean anything - and it lived only in the
development database, which gets reset routinely for unrelated reasons.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.tenancy import tenant_session
from app.modules.evaluation.models import EvalDataset, EvalItem
from app.modules.evaluation.portability import EXPORT_VERSION, export_dataset, import_dataset

pytestmark = pytest.mark.db


async def _seed(tenant_id: UUID, kb_id: UUID) -> UUID:
    async with tenant_session(tenant_id) as session:
        dataset = EvalDataset(
            tenant_id=tenant_id, kb_id=kb_id, name="Golden set", origin="generated"
        )
        session.add(dataset)
        await session.flush()
        session.add_all(
            [
                EvalItem(
                    tenant_id=tenant_id,
                    dataset_id=dataset.id,
                    question="What is the fee for Full Stack Java?",
                    reference_answer="45000 rupees.",
                    kind="answerable",
                    language="en",
                    ref_quote="The Full Stack Java programme costs 45000 rupees",
                    approved=True,
                    origin="generated",
                ),
                EvalItem(
                    tenant_id=tenant_id,
                    dataset_id=dataset.id,
                    question="Kitni fees hai Full Stack Java ki?",
                    reference_answer="45000 rupees.",
                    kind="answerable",
                    language="hinglish",
                    ref_quote="The Full Stack Java programme costs 45000 rupees",
                    approved=True,
                    origin="generated",
                ),
                EvalItem(
                    tenant_id=tenant_id,
                    dataset_id=dataset.id,
                    question="Who won the IPL last year?",
                    reference_answer="",
                    kind="unanswerable",
                    language="en",
                    ref_quote=None,
                    approved=False,
                    origin="generated",
                ),
            ]
        )
        return dataset.id


async def test_a_dataset_survives_a_round_trip_with_its_approvals(
    owner: dict[str, Any],
) -> None:
    tenant_id = UUID(owner["tenant_id"])
    dataset_id = await _seed(tenant_id, UUID(owner["kb_id"]))

    async with tenant_session(tenant_id) as session:
        exported = await export_dataset(session, dataset_id)

    assert exported["version"] == EXPORT_VERSION
    assert len(exported["items"]) == 3
    # The approval state is the human judgement and is the point of the file.
    # Keyed by question rather than by position: three items written in one
    # transaction share a created_at, so their order is not defined.
    approvals = {item["question"]: item["approved"] for item in exported["items"]}
    assert approvals["What is the fee for Full Stack Java?"] is True
    assert approvals["Kitni fees hai Full Stack Java ki?"] is True
    assert approvals["Who won the IPL last year?"] is False

    # Simulate the reset: the dataset is gone, the corpus is rebuilt.
    async with tenant_session(tenant_id) as session:
        for item in (
            await session.execute(select(EvalItem).where(EvalItem.dataset_id == dataset_id))
        ).scalars():
            await session.delete(item)
        dataset = await session.scalar(select(EvalDataset).where(EvalDataset.id == dataset_id))
        assert dataset is not None
        await session.delete(dataset)

    async with tenant_session(tenant_id) as session:
        report = await import_dataset(
            session, tenant_id=tenant_id, payload=exported, kb_id=UUID(owner["kb_id"])
        )

    assert report.created == 3
    assert report.updated == 0

    async with tenant_session(tenant_id) as session:
        restored = (
            (
                await session.execute(
                    select(EvalItem).where(EvalItem.dataset_id == report.dataset_id)
                )
            )
            .scalars()
            .all()
        )
    by_question = {item.question: item for item in restored}
    assert by_question["What is the fee for Full Stack Java?"].approved is True
    assert by_question["Who won the IPL last year?"].approved is False
    assert by_question["Kitni fees hai Full Stack Java ki?"].language == "hinglish"
    assert (
        by_question["What is the fee for Full Stack Java?"].ref_quote
        == "The Full Stack Java programme costs 45000 rupees"
    )


async def test_importing_the_same_file_twice_updates_rather_than_duplicates(
    owner: dict[str, Any],
) -> None:
    """The realistic sequence is export, reset, load, import - twice when
    something goes wrong in the middle of it."""
    tenant_id = UUID(owner["tenant_id"])
    dataset_id = await _seed(tenant_id, UUID(owner["kb_id"]))

    async with tenant_session(tenant_id) as session:
        exported = await export_dataset(session, dataset_id)
        first = await import_dataset(
            session, tenant_id=tenant_id, payload=exported, dataset_id=dataset_id
        )
        second = await import_dataset(
            session, tenant_id=tenant_id, payload=exported, dataset_id=dataset_id
        )

    assert first.created == 0
    assert first.updated == 3
    assert second.updated == 3

    async with tenant_session(tenant_id) as session:
        count = len(
            (await session.execute(select(EvalItem).where(EvalItem.dataset_id == dataset_id)))
            .scalars()
            .all()
        )
    assert count == 3


async def test_a_document_id_does_not_travel_but_the_quote_does(
    owner: dict[str, Any],
) -> None:
    """A document id is meaningless in another database, and importing a dangling
    one makes every retrieval metric wrong in a way that looks like a regression."""
    tenant_id = UUID(owner["tenant_id"])
    dataset_id = await _seed(tenant_id, UUID(owner["kb_id"]))

    async with tenant_session(tenant_id) as session:
        item = await session.scalar(
            select(EvalItem).where(EvalItem.dataset_id == dataset_id).limit(1)
        )
        assert item is not None
        item.ref_document_id = uuid4()

    async with tenant_session(tenant_id) as session:
        exported = await export_dataset(session, dataset_id)

    for entry in exported["items"]:
        assert "ref_document_id" not in entry
    assert any(entry["ref_quote"] for entry in exported["items"])


async def test_an_export_from_a_future_version_is_refused(owner: dict[str, Any]) -> None:
    tenant_id = UUID(owner["tenant_id"])
    async with tenant_session(tenant_id) as session:
        with pytest.raises(ValueError, match="unsupported export version"):
            await import_dataset(session, tenant_id=tenant_id, payload={"version": 99, "items": []})


async def test_the_endpoints_round_trip_through_the_api(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    tenant_id = UUID(owner["tenant_id"])
    dataset_id = await _seed(tenant_id, UUID(owner["kb_id"]))

    exported = await api.get(f"/api/v1/eval/datasets/{dataset_id}/export")
    assert exported.status_code == 200, exported.text
    payload = exported.json()

    imported = await api.post(
        f"/api/v1/knowledge-bases/{owner['kb_id']}/eval/datasets/import",
        json={"payload": payload, "name": "Restored"},
        headers=origin_headers,
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["created"] == 3
