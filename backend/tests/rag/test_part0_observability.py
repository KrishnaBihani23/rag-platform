"""Test group 1 (days 12-14 Part 0): what every answer now records about itself.

The theme is that an answer has to be re-judgeable after the config that produced
it has changed. That needs three things written down - the real user-visible
latency, the config snapshot, and the candidates that were retrieved but NOT
used - plus a limit on how fast answers can be demanded in the first place.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.tenancy import tenant_session
from app.modules.auth.ratelimit import MAX_PLAYGROUND_MESSAGES_PER_MINUTE
from app.modules.generation.models import Message, MessageSource
from app.modules.generation.pipeline import MAX_NEAR_MISS_SOURCES
from app.modules.generation.prompt import PROMPT_VERSION
from app.modules.ingestion.embedding import FakeEmbedder
from app.modules.ingestion.models import Chunk, Document, Source
from app.modules.retrieval.hybrid import Candidate
from app.modules.retrieval.rerank import Reranker
from app.modules.tenants.models import Bot

pytestmark = pytest.mark.db


class AlwaysRelevant(Reranker):
    """Scores everything well above the threshold, in the order given."""

    @property
    def model_name(self) -> str:
        return "always-relevant"

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        for position, candidate in enumerate(candidates):
            # Descending, so the reranked order is stable and predictable.
            candidate.rerank_score = 9.0 - position * 0.01
        return list(candidates)


@pytest.fixture(autouse=True)
def _wire_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.modules.generation import router as router_module
    from app.modules.generation.llm import FakeLLM

    monkeypatch.setattr(router_module, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(router_module, "get_reranker", lambda: AlwaysRelevant())
    monkeypatch.setattr("app.modules.generation.llm.get_llm", lambda: FakeLLM(mode="cited"))


async def _seed(owner: dict[str, Any], *, chunks: int = 1) -> UUID:
    """A bot with `chunks` retrievable chunks. Returns the bot id."""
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
        for index in range(chunks):
            session.add(
                Chunk(
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    document_id=document.id,
                    ordinal=index,
                    heading_path=f"Courses > Course {index}",
                    text=f"Course {index} costs {40000 + index * 1000} rupees for six months.",
                    token_count=12,
                    embedding=embedder.embed_query(f"fees {index}"),
                    metadata_={"source_type": "file", "page_start": index + 1},
                    flags=[],
                    index_version=1,
                )
            )
        await session.flush()
        return bot.id


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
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


async def _ask(
    api: AsyncClient, origin_headers: dict[str, str], bot_id: UUID, message: str
) -> list[tuple[str, dict[str, Any]]]:
    response = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": message},
        headers=origin_headers,
    )
    assert response.status_code == 200, response.text
    return _parse_sse(response.text)


async def _assistant_message(tenant_id: UUID) -> Message:
    async with tenant_session(tenant_id) as session:
        message = await session.scalar(
            select(Message).where(Message.role == "assistant").order_by(Message.created_at.desc())
        )
    assert message is not None
    return message


# --- 1. the user-visible latency -------------------------------------------


async def test_first_token_ms_is_recorded_and_is_at_least_the_model_ttft(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """first_token_ms covers everything ttft_ms covers, plus the work before it.

    It cannot be smaller without one of the two clocks being wrong, which is the
    bug this guards: the old code reported ttft_ms as "time to first token" and
    silently omitted embedding, retrieval and reranking.
    """
    bot_id = await _seed(owner)
    await _ask(api, origin_headers, bot_id, "What is the fee?")

    message = await _assistant_message(UUID(owner["tenant_id"]))

    assert message.first_token_ms is not None
    assert message.ttft_ms is not None
    assert (
        message.first_token_ms >= message.ttft_ms
    ), "the user's wait includes the model's wait, so it can never be shorter"
    assert message.total_ms is not None
    assert message.total_ms >= message.first_token_ms


async def test_a_smalltalk_answer_records_a_first_token_time_but_no_model_ttft(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """Smalltalk never calls the model, so only the user-visible clock applies."""
    bot_id = await _seed(owner)
    await _ask(api, origin_headers, bot_id, "hi")

    message = await _assistant_message(UUID(owner["tenant_id"]))

    assert message.answer_status == "smalltalk"
    assert message.first_token_ms is not None
    assert message.ttft_ms is None


# --- 2. the progress stages -------------------------------------------------


async def test_the_status_stages_arrive_in_order_before_any_token(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)
    events = await _ask(api, origin_headers, bot_id, "What is the fee?")
    names = [name for name, _ in events]

    assert [data["stage"] for name, data in events if name == "status"] == [
        "searching",
        "reading",
        "writing",
    ]
    last_status = max(index for index, name in enumerate(names) if name == "status")
    assert last_status < names.index("token")


async def test_smalltalk_emits_no_stages_because_there_is_no_work_to_report(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """The shortcut answers from config with no retrieval and no model call, so a
    "searching" label would be a lie."""
    bot_id = await _seed(owner)
    events = await _ask(api, origin_headers, bot_id, "hi")

    assert [name for name, _ in events] == ["meta", "token", "final", "done"]


# --- 3. the config snapshot -------------------------------------------------


async def test_the_config_snapshot_is_stored_on_the_assistant_message(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    bot_id = await _seed(owner)
    await _ask(api, origin_headers, bot_id, "What is the fee?")

    message = await _assistant_message(UUID(owner["tenant_id"]))
    snapshot = message.config_snapshot

    # Everything needed to re-judge this answer against a different config.
    for key in (
        "reranker",
        "reranker_model",
        "rerank_depth",
        "rerank_min_score",
        "rag_context_k",
        "llm_model",
        "prompt_version",
        "index_version",
        "keyword_fallback_used",
    ):
        assert key in snapshot, f"{key} missing from the config snapshot"

    assert snapshot["prompt_version"] == PROMPT_VERSION
    assert snapshot["index_version"] == 1
    # The reranker actually used, not merely the one configured - an eval run can
    # override it, and the snapshot has to reflect what ran.
    assert snapshot["reranker_model"] == "always-relevant"
    assert isinstance(snapshot["keyword_fallback_used"], bool)


async def test_a_smalltalk_answer_still_records_the_config(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """Otherwise a tenant's cheapest answers would be the ones with no provenance."""
    bot_id = await _seed(owner)
    await _ask(api, origin_headers, bot_id, "hello")

    message = await _assistant_message(UUID(owner["tenant_id"]))
    assert message.config_snapshot.get("prompt_version") == PROMPT_VERSION


# --- 4. the near misses -----------------------------------------------------


async def test_candidates_that_missed_the_context_are_kept_and_capped(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """ "Why was the right chunk not used?" needs the unused chunks on record.

    With 25 retrievable chunks and a context of 5, there are 20 near misses and
    only MAX_NEAR_MISS_SOURCES of them are worth keeping.
    """
    bot_id = await _seed(owner, chunks=25)
    await _ask(api, origin_headers, bot_id, "What is the fee?")

    tenant_id = UUID(owner["tenant_id"])
    message = await _assistant_message(tenant_id)
    async with tenant_session(tenant_id) as session:
        sources = (
            (
                await session.execute(
                    select(MessageSource)
                    .where(MessageSource.message_id == message.id)
                    .order_by(MessageSource.rank)
                )
            )
            .scalars()
            .all()
        )

    in_context = [s for s in sources if s.in_context]
    near_misses = [s for s in sources if not s.in_context]

    assert len(in_context) == 5, "the context is RAG_CONTEXT_K wide"
    assert len(near_misses) == MAX_NEAR_MISS_SOURCES
    assert len(sources) == 5 + MAX_NEAR_MISS_SOURCES

    # The in-context rows rank first, so `ORDER BY rank` reads as "what was used,
    # then what nearly was".
    assert [s.rank for s in sources] == list(range(1, len(sources) + 1))
    assert all(s.in_context for s in sources[:5])

    # And each row carries enough to recognise the chunk without a join - the
    # point of keeping it at all.
    for source in sources:
        assert source.text_snippet, "a near miss with no text answers nothing"
        assert source.heading_path_snapshot
        assert source.filename_snapshot == "prospectus.docx"


async def test_near_misses_are_recorded_even_when_nothing_was_cited(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any], monkeypatch: Any
) -> None:
    """An uncited answer becomes the fallback; the retrieval behind it still
    matters, and is in fact the thing one would want to look at."""
    from app.modules.generation.llm import FakeLLM

    monkeypatch.setattr("app.modules.generation.llm.get_llm", lambda: FakeLLM(mode="uncited"))

    bot_id = await _seed(owner, chunks=8)
    await _ask(api, origin_headers, bot_id, "What is the fee?")

    tenant_id = UUID(owner["tenant_id"])
    message = await _assistant_message(tenant_id)
    async with tenant_session(tenant_id) as session:
        sources = (
            (
                await session.execute(
                    select(MessageSource).where(MessageSource.message_id == message.id)
                )
            )
            .scalars()
            .all()
        )

    assert message.answer_status == "no_info"
    assert message.status_reason == "uncited_answer"
    assert len(sources) == 8
    assert not any(s.cited for s in sources)
    assert sum(1 for s in sources if s.in_context) == 5


# --- 7. the playground rate limit -------------------------------------------


async def test_the_playground_refuses_a_flood_with_a_429_in_the_standard_shape(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """Each message costs an embedding, a rerank and a completion, so the limit
    protects the tenant's own balance from a loop."""
    bot_id = await _seed(owner)

    # Smalltalk, so the budget is spent on the limiter rather than on retrieval.
    for _ in range(MAX_PLAYGROUND_MESSAGES_PER_MINUTE):
        response = await api.post(
            f"/api/v1/bots/{bot_id}/playground/chat",
            json={"message": "hi"},
            headers=origin_headers,
        )
        assert response.status_code == 200

    refused = await api.post(
        f"/api/v1/bots/{bot_id}/playground/chat",
        json={"message": "hi"},
        headers=origin_headers,
    )

    assert refused.status_code == 429
    body = refused.json()
    assert body["error"]["code"] == "rate_limited"
    assert body["error"]["request_id"]
    assert body["error"]["limit_per_minute"] == MAX_PLAYGROUND_MESSAGES_PER_MINUTE
    assert body["error"]["retry_after_seconds"] == 60
    # A refusal must not be a 200 with an error frame: the client needs to tell
    # "throttled" from "answered badly".
    assert not refused.headers["content-type"].startswith("text/event-stream")


async def test_the_limit_is_per_user_so_one_member_cannot_lock_out_another(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A tenant-wide counter would let one person's script silence their
    colleagues, which is a worse failure than the spend it prevents."""
    from app.modules.auth.ratelimit import _playground_key, check_playground_allowed

    user_id = owner["user_id"]
    from app.core import redis as redis_module

    for _ in range(MAX_PLAYGROUND_MESSAGES_PER_MINUTE):
        await redis_module.redis_client.incr(_playground_key(user_id))

    assert (await check_playground_allowed(user_id)).allowed is False
    # A different user in the same tenant is untouched.
    assert (await check_playground_allowed("00000000-0000-0000-0000-000000000001")).allowed is True
