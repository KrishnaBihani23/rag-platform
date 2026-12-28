"""The widget's chat stream, feedback and history, and the CORS it answers with."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import select, update

from app.core.config import get_settings
from app.core.tenancy import tenant_session
from app.modules.generation.models import Conversation, Message
from tests.widget.conftest import (
    ALLOWED_ORIGIN,
    bearer,
    make_token,
)

pytestmark = pytest.mark.db


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in body.strip().split("\n\n"):
        name, payload = None, {}
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: "):
                payload = json.loads(line[6:])
        if name:
            out.append((name, payload))
    return out


async def _ask(api: AsyncClient, token: str, message: str, **extra: Any) -> list[Any]:
    response = await api.post(
        "/w/v1/chat", json={"message": message, **extra}, headers=bearer(token)
    )
    assert response.status_code == 200, response.text
    return _events(response.text)


# --- the stream ------------------------------------------------------------------


async def test_the_stream_has_the_playgrounds_event_format(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    response = await api.post(
        "/w/v1/chat",
        json={"message": "What is the fee for Full Stack Java?"},
        headers=bearer(make_token(bot)),
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"

    events = _events(response.text)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert names[-2] == "final"
    assert set(names[1:-2]) <= {"status", "token"}
    # The stages arrive before the first token, which is what they are for.
    assert [d["stage"] for n, d in events if n == "status"] == ["searching", "reading", "writing"]
    assert max(i for i, n in enumerate(names) if n == "status") < names.index("token")

    final = next(d for n, d in events if n == "final")
    assert final["answer_status"] == "answered"
    assert final["citations"][0]["title"] == "Prospectus"


async def test_a_widget_conversation_is_stored_on_the_widget_channel_for_that_visitor(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    await _ask(api, make_token(bot, visitor_id="alice"), "hello")

    async with tenant_session(bot["tenant_id"]) as session:
        conversation = await session.scalar(select(Conversation))
    assert conversation is not None
    assert conversation.channel == "widget"
    assert conversation.visitor_id == "alice"
    assert conversation.bot_id == bot["bot_id"]


async def test_a_streamed_answer_is_traced_with_the_widget_channel(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    from app.core.observability.exporter import MemoryExporter, set_exporter

    memory = MemoryExporter()
    set_exporter(memory)
    get_settings.cache_clear()
    import os

    os.environ["LANGFUSE_ENABLED"] = "true"
    os.environ["LANGFUSE_PUBLIC_KEY"] = "pk"
    os.environ["LANGFUSE_SECRET_KEY"] = "sk"
    get_settings.cache_clear()
    try:
        await _ask(api, make_token(bot), "What is the fee?")
    finally:
        for key in ("LANGFUSE_ENABLED", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
            os.environ.pop(key, None)
        set_exporter(None)
        get_settings.cache_clear()

    assert memory.traces, "the widget chat produced no trace"
    assert "channel:widget" in memory.last.tags


# --- feedback ------------------------------------------------------------------------


async def _final_message_id(api: AsyncClient, token: str, **extra: Any) -> str:
    events = await _ask(api, token, "What is the fee for Full Stack Java?", **extra)
    return next(d for n, d in events if n == "final")["message_id"]


async def test_feedback_is_stored_with_its_comment_and_a_timestamp(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    token = make_token(bot)
    message_id = await _final_message_id(api, token)

    response = await api.post(
        "/w/v1/feedback",
        json={"message_id": message_id, "rating": "down", "comment": "Wrong fee quoted"},
        headers=bearer(token),
    )
    assert response.status_code == 200

    async with tenant_session(bot["tenant_id"]) as session:
        message = await session.scalar(select(Message).where(Message.id == UUID(message_id)))
    assert message is not None
    assert message.feedback == "down"
    assert message.feedback_comment == "Wrong fee quoted"
    assert message.feedback_at is not None


async def test_feedback_can_be_changed_and_a_comment_added_afterwards(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    """The panel sends the rating immediately and the comment as a second call."""
    token = make_token(bot)
    message_id = await _final_message_id(api, token)

    await api.post(
        "/w/v1/feedback", json={"message_id": message_id, "rating": "down"}, headers=bearer(token)
    )
    await api.post(
        "/w/v1/feedback",
        json={"message_id": message_id, "rating": "down", "comment": "too vague"},
        headers=bearer(token),
    )
    async with tenant_session(bot["tenant_id"]) as session:
        message = await session.scalar(select(Message).where(Message.id == UUID(message_id)))
    assert message is not None and message.feedback_comment == "too vague"


@pytest.mark.parametrize(
    "payload",
    [
        {"rating": "sideways"},
        {"rating": "up", "comment": "x" * 501},
        {"rating": ""},
    ],
)
async def test_invalid_feedback_is_refused(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any, payload: dict[str, Any]
) -> None:
    token = make_token(bot)
    message_id = await _final_message_id(api, token)
    response = await api.post(
        "/w/v1/feedback", json={"message_id": message_id, **payload}, headers=bearer(token)
    )
    assert response.status_code == 422


async def test_feedback_on_a_users_own_question_is_refused(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    """Only assistant messages can be rated."""
    token = make_token(bot)
    events = await _ask(api, token, "What is the fee?")
    user_message_id = next(d for n, d in events if n == "meta")["user_message_id"]

    response = await api.post(
        "/w/v1/feedback",
        json={"message_id": user_message_id, "rating": "up"},
        headers=bearer(token),
    )
    assert response.status_code == 404


async def test_a_thumbs_down_scores_the_langfuse_trace_and_a_thumbs_up_does_not(
    api: AsyncClient,
    bot: dict[str, Any],
    fake_llm: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scored: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        "app.modules.widget.router._score_trace",
        lambda trace_id, comment: scored.append((trace_id, comment)),
    )
    token = make_token(bot)
    message_id = await _final_message_id(api, token)
    async with tenant_session(bot["tenant_id"]) as session:
        await session.execute(
            update(Message)
            .where(Message.id == UUID(message_id))
            .values(langfuse_trace_id="trace-abc123")
        )

    await api.post(
        "/w/v1/feedback", json={"message_id": message_id, "rating": "up"}, headers=bearer(token)
    )
    assert scored == []

    await api.post(
        "/w/v1/feedback",
        json={"message_id": message_id, "rating": "down", "comment": "wrong"},
        headers=bearer(token),
    )
    assert scored == [("trace-abc123", "wrong")]


async def test_a_message_with_no_trace_is_rated_without_error(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    """Sampled-out answers have no trace; feedback must still be recorded."""
    token = make_token(bot)
    message_id = await _final_message_id(api, token)
    response = await api.post(
        "/w/v1/feedback", json={"message_id": message_id, "rating": "down"}, headers=bearer(token)
    )
    assert response.status_code == 200


async def test_the_feedback_comment_text_is_never_logged(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "my number is 9876543210 and I was unhappy"
    token = make_token(bot)
    message_id = await _final_message_id(api, token)
    await api.post(
        "/w/v1/feedback",
        json={"message_id": message_id, "rating": "down", "comment": secret},
        headers=bearer(token),
    )
    out = capsys.readouterr()
    assert secret not in out.out + out.err


# --- history ----------------------------------------------------------------------------


async def test_history_returns_the_last_twenty_messages_oldest_first(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This test is about history, not rate limiting: thirteen questions in one
    # minute would otherwise (correctly) trip the per-visitor limit.
    monkeypatch.setattr("app.modules.widget.limits.VISITOR_MESSAGES_PER_MINUTE", 1000)
    token = make_token(bot, visitor_id="chatty")
    first = await _ask(api, token, "message 0")
    conversation_id = next(d for n, d in first if n == "meta")["conversation_id"]
    for n in range(1, 13):
        await _ask(api, token, f"message {n}", conversation_id=conversation_id)

    history = (
        await api.get(
            "/w/v1/conversations/current",
            params={"conversation_id": conversation_id},
            headers=bearer(token),
        )
    ).json()

    assert history["conversation_id"] == conversation_id
    assert len(history["messages"]) == 20, "13 questions and 13 answers, capped at 20"
    stamps = [m["created_at"] for m in history["messages"]]
    assert stamps == sorted(stamps), "oldest first, so the panel can render in order"
    assert history["messages"][-1]["role"] == "assistant"


async def test_history_without_a_conversation_id_is_empty_not_an_error(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    response = await api.get("/w/v1/conversations/current", headers=bearer(make_token(bot)))
    assert response.status_code == 200
    assert response.json() == {"conversation_id": None, "messages": []}


# --- CORS ----------------------------------------------------------------------------------


async def test_error_responses_carry_the_widget_origin_so_the_browser_can_read_them(
    api: AsyncClient,
) -> None:
    """Without this, a 401 or 429 from a different hostname is hidden by the
    browser and the visitor sees "you appear to be offline" instead of the real
    message."""
    response = await api.post("/w/v1/chat", json={"message": "hi"})
    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == get_settings().widget_origin


async def test_chat_preflight_allows_only_the_widget_origin(api: AsyncClient) -> None:
    response = await api.options(
        "/w/v1/chat",
        headers={"Origin": "https://evil.com", "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 204
    allowed = response.headers["access-control-allow-origin"]
    assert allowed == get_settings().widget_origin
    assert allowed != "https://evil.com"
    assert "access-control-allow-credentials" not in response.headers


async def test_the_dashboards_credentialed_cors_does_not_leak_onto_the_widget(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    """The dashboard's CORS is scoped to /api/v1. App-wide, it would answer every
    widget preflight itself with a 400 before the widget's own handler ran."""
    response = await api.options(
        "/w/v1/session",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 204
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert "access-control-allow-credentials" not in response.headers


async def test_the_widget_endpoints_set_no_cookies(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    """No ambient credentials anywhere on this surface is what keeps CSRF off it."""
    token = make_token(bot)
    for response in (
        await api.post(
            "/w/v1/session", json={"site_key": bot["site_key"]}, headers={"Origin": ALLOWED_ORIGIN}
        ),
        await api.post("/w/v1/chat", json={"message": "hi"}, headers=bearer(token)),
        await api.get(f"/w/v1/config/{bot['site_key']}"),
    ):
        assert "set-cookie" not in response.headers
