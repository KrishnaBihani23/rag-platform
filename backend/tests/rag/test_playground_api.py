"""Test group 7: the SSE endpoint, its event order, auth and persistence."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.core.tenancy import tenant_session
from app.modules.generation.models import Message, MessageSource
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import Reranker
from app.modules.tenants.models import Bot

pytestmark = pytest.mark.db


class AlwaysRelevant(Reranker):
    @property
    def model_name(self) -> str:
        return "always-relevant"

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        for candidate in candidates:
            candidate.rerank_score = 9.0
        return list(candidates)


@pytest.fixture(autouse=True)
def _wire_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Points the router's factories at deterministic implementations.

    Patched on the ROUTER module, not the source modules: the router imports the
    names directly, so patching where they were defined would have no effect.
    """
    from app.modules.generation import router as router_module
    from app.modules.generation.llm import FakeLLM

    monkeypatch.setattr(router_module, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(router_module, "get_reranker", lambda: AlwaysRelevant())
    monkeypatch.setattr("app.modules.generation.llm.get_llm", lambda: FakeLLM(mode="cited"))


async def _seed(owner: dict[str, Any]) -> UUID:
    """A bot with one retrievable chunk. Returns the bot id."""
    tenant_id = UUID(owner["tenant_id"])
    kb_id = UUID(owner["kb_id"])
    embedder = FakeEmbedder()

    async with tenant_session(tenant_id) as session:
        bot = await session.scalar(select(Bot).where(Bot.kb_id == kb_id))
        assert bot is not None
        source = Source(
            tenant_id=tenant_id,
            kb_id=kb_id,
            type="file",
            url=None,
            crawl_config=None,
            status="ready",
        )
        session.add(source)
        await session.flush()
        document = Document(
            tenant_id=tenant_id,
            kb_id=kb_id,
            source_id=source.id,
            url=None,
            canonical_url=None,
            filename="prospectus.docx",
            title="Prospectus",
            content_hash="h1",
            metadata_={"kind": "docx"},
            status="indexed",
            version=1,
        )
        session.add(document)
        await session.flush()
        session.add(
            Chunk(
                tenant_id=tenant_id,
                kb_id=kb_id,
                document_id=document.id,
                ordinal=0,
                heading_path="Courses > Full Stack Java",
                text="The Full Stack Java course costs 45000 rupees for six months.",
                token_count=12,
                embedding=embedder.embed_query("fees"),
                metadata_={"source_type": "file", "page_start": 2},
                flags=[],
                index_version=1,
            )
        )
        await session.flush()
        return bot.id


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Frames as (event, data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        name = None
        payload = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: "))
        if name is not None:
            events.append((name, payload or {}))
    return events


async def test_the_event_order_is_meta_status_tokens_final_done(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)

    response = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "What is the fee for Full Stack Java?"},
        headers=origin_headers,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    # Without this a reverse proxy buffers the whole stream and streaming is moot.
    assert response.headers.get("x-accel-buffering") == "no"

    events = _parse_sse(response.text)
    names = [name for name, _ in events]

    assert names[0] == "meta"
    assert names[-1] == "done"
    assert "final" in names
    assert names.index("final") == len(names) - 2
    # Between meta and final there are only status and token frames.
    assert set(names[1 : names.index("final")]) <= {"status", "token"}
    assert names.count("token") >= 1

    # PART 0: the progress stages must all arrive BEFORE the first token, which
    # is the whole point of them - they exist to fill the gap that embedding,
    # retrieval and reranking leave before the model says anything.
    first_token = names.index("token")
    stages = [data["stage"] for name, data in events if name == "status"]
    assert stages == ["searching", "reading", "writing"]
    assert all(index < first_token for index, name in enumerate(names) if name == "status")

    meta = events[0][1]
    assert meta["conversation_id"] and meta["message_id"]

    final = next(data for name, data in events if name == "final")
    assert final["answer_status"] == "answered"
    assert final["citations"]
    citation = final["citations"][0]
    assert citation["title"] == "Prospectus"
    assert citation["page_start"] == 2
    assert citation["heading_path"] == "Courses > Full Stack Java"
    assert citation["snippet"]


async def test_the_conversation_and_sources_are_persisted(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)

    response = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "What is the fee for Full Stack Java?"},
        headers=origin_headers,
    )
    events = _parse_sse(response.text)
    conversation_id = events[0][1]["conversation_id"]

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        messages = (
            (await session.execute(select(Message).order_by(Message.created_at))).scalars().all()
        )
        sources = (await session.execute(select(MessageSource))).scalars().all()

    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].ttft_ms is not None
    assert messages[1].total_ms is not None
    assert messages[1].tokens_in and messages[1].tokens_out
    assert messages[1].cost_inr is not None
    assert sources

    # And it reads back through the API.
    detail = await api.get(f"/api/v1/conversations/{conversation_id}")
    assert detail.status_code == 200
    payload = detail.json()
    assert len(payload["messages"]) == 2
    assistant = payload["messages"][1]
    assert assistant["answer_status"] == "answered"
    assert assistant["citations"]
    assert assistant["sources"]
    assert assistant["sources"][0]["rerank_score"] == 9.0


async def test_a_message_over_the_limit_is_rejected(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)

    response = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "x" * 1001},
        headers=origin_headers,
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "message_too_long"
    assert response.json()["error"]["max_chars"] == 1000

    # Exactly at the limit is fine.
    ok = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "x" * 1000},
        headers=origin_headers,
    )
    assert ok.status_code == 200


async def test_an_empty_message_is_rejected(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)
    response = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "   "},
        headers=origin_headers,
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_message"


async def test_another_tenants_bot_is_a_404(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A 404 before the stream opens, not an error event inside a 200."""
    await _seed(owner)
    from app.modules.tenants.services import create_tenant_with_defaults

    other = await create_tenant_with_defaults(
        name="Other Institute", owner_email="other-pg@example.com"
    )

    response = await api.post(
        f"/api/v1/bots/{other.bot_id}/playground/chat",
        json={"message": "What is the fee?"},
        headers=origin_headers,
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"

    assert (await api.get(f"/api/v1/bots/{other.bot_id}/conversations")).status_code == 404
    assert (await api.get(f"/api/v1/conversations/{uuid4()}")).status_code == 404


async def test_an_unauthenticated_request_is_401(
    origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as anonymous:
        response = await anonymous.post(
            f"/api/v1/bots/{bot_id}/playground/chat",
            json={"message": "What is the fee?"},
            headers=origin_headers,
        )
    assert response.status_code == 401


async def test_a_follow_up_reuses_the_conversation(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)

    first = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "What is the fee for Full Stack Java?"},
        headers=origin_headers,
    )
    conversation_id = _parse_sse(first.text)[0][1]["conversation_id"]

    second = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "Can I pay it in instalments?", "conversation_id": conversation_id},
        headers=origin_headers,
    )
    assert _parse_sse(second.text)[0][1]["conversation_id"] == conversation_id

    listed = await api.get(f"/api/v1/bots/{bot_id}/conversations")
    assert listed.status_code == 200
    conversations = listed.json()
    assert len(conversations) == 1
    assert conversations[0]["message_count"] == 4
    assert conversations[0]["preview"]


async def test_the_playground_is_open_to_any_member_role(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A viewer may test the bot; only the debug tooling is restricted."""
    bot_id = await _seed(owner)

    from sqlalchemy import text as sql_text

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        result = await session.execute(
            sql_text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :t"),
            {"t": owner["tenant_id"]},
        )
    assert result.rowcount == 1

    response = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "What is the fee for Full Stack Java?"},
        headers=origin_headers,
    )
    assert response.status_code == 200


async def test_search_debug_returns_four_lists_and_calls_no_model(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    await _seed(owner)

    from app.modules.retrieval import router as retrieval_router

    monkey_embedder = FakeEmbedder()
    retrieval_router.get_embedder = lambda: monkey_embedder  # type: ignore[assignment]
    retrieval_router.get_reranker = lambda: AlwaysRelevant()  # type: ignore[assignment]

    response = await api.post(
        f"/api/v1/knowledge-bases/{owner['kb_id']}/search-debug",
        json={"query": "45000"},
        headers=origin_headers,
    )
    assert response.status_code == 200, response.text
    payload = response.json()

    for key in ("dense", "keyword", "fused", "reranked"):
        assert key in payload
    assert payload["keyword"], "the exact number should match by keyword"
    assert payload["dense"], "dense search should always return candidates"
    assert payload["reranker_model"] == "always-relevant"
    assert payload["would_answer"] is True
    assert payload["best_rerank_score"] == 9.0
    for key in ("embed_ms", "dense_ms", "keyword_ms", "fuse_ms", "rerank_ms", "total_ms"):
        assert isinstance(payload[key], int)

    # No conversation or message was created: this endpoint never answers.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        assert (await session.execute(select(Message))).scalars().all() == []


async def test_search_debug_is_owner_admin_only(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    await _seed(owner)
    from sqlalchemy import text as sql_text

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        await session.execute(
            sql_text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :t"),
            {"t": owner["tenant_id"]},
        )

    response = await api.post(
        f"/api/v1/knowledge-bases/{owner['kb_id']}/search-debug",
        json={"query": "fees"},
        headers=origin_headers,
    )
    assert response.status_code == 403
