"""Test group 3 (part): the evaluation endpoints, their roles and their isolation.

Owner/admin only, and another tenant's id is a 404 rather than a 403 - whether a
dataset exists is itself information about someone else's account.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.tenancy import tenant_session
from app.modules.evaluation.models import EvalDataset, EvalItem, EvalRun

pytestmark = pytest.mark.db


@pytest.fixture(autouse=True)
def _no_real_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stops the endpoints queueing real Celery work.

    The task itself is tested in test_runner.py against the real pipeline; these
    tests are about the HTTP surface, and a broker call here would either hang or
    spend money depending on what is listening.
    """
    sent: list[tuple[str, tuple[Any, ...]]] = []

    class _Recorder:
        def __init__(self, name: str) -> None:
            self.name = name

        def delay(self, *args: Any) -> None:
            sent.append((self.name, args))

    import app.workers.tasks.evaluation as tasks

    monkeypatch.setattr(tasks, "generate_dataset", _Recorder("generate"), raising=False)
    monkeypatch.setattr(tasks, "run_eval", _Recorder("run"), raising=False)


async def _dataset(owner: dict[str, Any], **kwargs: Any) -> UUID:
    tenant_id = UUID(owner["tenant_id"])
    async with tenant_session(tenant_id) as session:
        dataset = EvalDataset(
            tenant_id=tenant_id,
            kb_id=UUID(owner["kb_id"]),
            name=kwargs.get("name", "test set"),
            origin=kwargs.get("origin", "generated"),
        )
        session.add(dataset)
        await session.flush()
        return dataset.id


async def _item(owner: dict[str, Any], dataset_id: UUID, **kwargs: Any) -> UUID:
    tenant_id = UUID(owner["tenant_id"])
    async with tenant_session(tenant_id) as session:
        item = EvalItem(
            tenant_id=tenant_id,
            dataset_id=dataset_id,
            question=kwargs.get("question", "What is the fee?"),
            reference_answer=kwargs.get("reference_answer", "45000 rupees."),
            kind=kwargs.get("kind", "answerable"),
            language=kwargs.get("language", "en"),
            ref_quote=kwargs.get("ref_quote", "costs 45000 rupees"),
            approved=kwargs.get("approved", False),
            origin=kwargs.get("origin", "generated"),
        )
        session.add(item)
        await session.flush()
        return item.id


# --- datasets ----------------------------------------------------------------


async def test_generating_a_dataset_creates_it_and_queues_the_work(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    response = await api.post(
        f"/api/v1/knowledge-bases/{owner['kb_id']}/eval/datasets/generate",
        json={"n_answerable": 12, "n_unanswerable": 4},
        headers=origin_headers,
    )

    # 202: the row exists, its questions do not yet.
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        dataset = await session.scalar(
            select(EvalDataset).where(EvalDataset.id == UUID(body["id"]))
        )
    assert dataset is not None
    assert dataset.kb_id == UUID(owner["kb_id"])


async def test_generating_against_another_tenants_knowledge_base_is_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    response = await api.post(
        f"/api/v1/knowledge-bases/{uuid4()}/eval/datasets/generate",
        json={"n_answerable": 1, "n_unanswerable": 0},
        headers=origin_headers,
    )
    assert response.status_code == 404


async def test_listing_datasets_reports_how_many_are_approved(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """The count a reviewer needs: a run uses approved items only."""
    dataset_id = await _dataset(owner)
    await _item(owner, dataset_id, approved=True)
    await _item(owner, dataset_id, approved=False, question="Is there a hostel?")

    response = await api.get(
        f"/api/v1/knowledge-bases/{owner['kb_id']}/eval/datasets", headers=origin_headers
    )
    assert response.status_code == 200
    [entry] = response.json()
    assert entry["id"] == str(dataset_id)
    assert entry["item_count"] == 2
    assert entry["approved_count"] == 1


# --- items -------------------------------------------------------------------


async def test_items_can_be_listed_and_filtered_by_kind(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    dataset_id = await _dataset(owner)
    await _item(owner, dataset_id)
    await _item(owner, dataset_id, kind="unanswerable", question="Who won the IPL?")

    everything = await api.get(f"/api/v1/eval/datasets/{dataset_id}/items", headers=origin_headers)
    assert len(everything.json()) == 2

    refusals = await api.get(
        f"/api/v1/eval/datasets/{dataset_id}/items?kind=unanswerable", headers=origin_headers
    )
    assert [item["question"] for item in refusals.json()] == ["Who won the IPL?"]


async def test_approving_an_item_is_a_patch(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """The human review step. Nothing generated counts until someone has looked."""
    dataset_id = await _dataset(owner)
    item_id = await _item(owner, dataset_id, approved=False)

    response = await api.patch(
        f"/api/v1/eval/items/{item_id}", json={"approved": True}, headers=origin_headers
    )
    assert response.status_code == 200
    assert response.json()["approved"] is True

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        item = await session.scalar(select(EvalItem).where(EvalItem.id == item_id))
    assert item is not None and item.approved is True


async def test_a_patch_changes_only_the_fields_it_names(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    dataset_id = await _dataset(owner)
    item_id = await _item(owner, dataset_id, question="original", approved=True)

    response = await api.patch(
        f"/api/v1/eval/items/{item_id}", json={"question": "reworded"}, headers=origin_headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "reworded"
    # approved was not in the payload, so it is untouched.
    assert body["approved"] is True
    assert body["ref_quote"] == "costs 45000 rupees"


async def test_a_manual_item_can_be_added_and_is_approved_by_default(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A human wrote it, so it needs no review."""
    dataset_id = await _dataset(owner)
    response = await api.post(
        f"/api/v1/eval/datasets/{dataset_id}/items",
        json={"question": "Do you run evening batches?", "reference_answer": "Yes."},
        headers=origin_headers,
    )
    assert response.status_code == 201
    body = response.json()
    assert body["approved"] is True
    assert body["origin"] == "manual"


async def test_another_tenants_item_is_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    response = await api.patch(
        f"/api/v1/eval/items/{uuid4()}", json={"approved": True}, headers=origin_headers
    )
    assert response.status_code == 404


# --- runs ---------------------------------------------------------------------


async def test_creating_a_run_queues_it_with_its_overrides(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    dataset_id = await _dataset(owner)
    response = await api.post(
        "/api/v1/eval/runs",
        json={
            "dataset_id": str(dataset_id),
            "label": "rerank depth 15",
            "config_overrides": {"rerank_depth": 15},
        },
        headers=origin_headers,
    )
    assert response.status_code == 202
    run_id = UUID(response.json()["id"])

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        run = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
    assert run is not None
    assert run.status == "queued"
    assert run.config["overrides"] == {"rerank_depth": 15}


async def test_an_unknown_config_override_is_rejected(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A typo would otherwise produce a run labelled "rerank depth 15" that
    quietly used 30 - and that number could reach a committed baseline."""
    dataset_id = await _dataset(owner)
    response = await api.post(
        "/api/v1/eval/runs",
        json={
            "dataset_id": str(dataset_id),
            "label": "typo",
            "config_overrides": {"rerank_dept": 15},
        },
        headers=origin_headers,
    )
    assert response.status_code == 422
    assert "rerank_dept" in response.text


async def test_a_run_for_another_tenants_dataset_is_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    response = await api.post(
        "/api/v1/eval/runs",
        json={"dataset_id": str(uuid4()), "label": "nope"},
        headers=origin_headers,
    )
    assert response.status_code == 404


async def test_compare_is_routed_before_the_run_id_parameter(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """Guards a real ordering bug: declared after /eval/runs/{run_id}, the word
    "compare" is matched as a run id and every request 422s on the uuid parse."""
    dataset_id = await _dataset(owner)
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        runs = [
            EvalRun(
                tenant_id=UUID(owner["tenant_id"]),
                dataset_id=dataset_id,
                label=label,
                config={},
                status="succeeded",
                metrics={"reranked.hit@5": value},
            )
            for label, value in (("before", 0.9), ("after", 0.8))
        ]
        session.add_all(runs)
        await session.flush()
        a, b = runs[0].id, runs[1].id

    response = await api.get(f"/api/v1/eval/runs/compare?a={a}&b={b}", headers=origin_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["a"]["label"] == "before"
    assert body["b"]["label"] == "after"
    delta = next(d for d in body["deltas"] if d["metric"] == "reranked.hit@5")
    assert delta["delta"] == pytest.approx(-0.1)


async def test_getting_a_run_returns_its_metrics(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    dataset_id = await _dataset(owner)
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        run = EvalRun(
            tenant_id=UUID(owner["tenant_id"]),
            dataset_id=dataset_id,
            label="baseline",
            config={},
            status="succeeded",
            metrics={"reranked.hit@5": 0.9},
        )
        session.add(run)
        await session.flush()
        run_id = run.id

    response = await api.get(f"/api/v1/eval/runs/{run_id}", headers=origin_headers)
    assert response.status_code == 200
    assert response.json()["metrics"]["reranked.hit@5"] == 0.9


# --- roles ----------------------------------------------------------------------


async def test_a_viewer_cannot_reach_the_evaluation_api(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """Generating and running both spend the tenant's budget, and results expose
    chunk text."""
    from sqlalchemy import text

    # Demoted in place, inside a tenant context: the Part-0.2 policy split means
    # an UPDATE with no tenant set silently affects zero rows.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        result = await session.execute(
            text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :t"),
            {"t": owner["tenant_id"]},
        )
    assert result.rowcount == 1

    assert (
        await api.get(
            f"/api/v1/knowledge-bases/{owner['kb_id']}/eval/datasets", headers=origin_headers
        )
    ).status_code == 403
    assert (
        await api.post(
            "/api/v1/eval/runs",
            json={"dataset_id": str(uuid4()), "label": "nope"},
            headers=origin_headers,
        )
    ).status_code == 403


async def test_an_unauthenticated_request_is_401(api: AsyncClient) -> None:
    response = await api.get(f"/api/v1/eval/datasets/{uuid4()}/items")
    assert response.status_code == 401
