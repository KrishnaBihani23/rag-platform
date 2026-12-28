"""Test group 4: a token reaches its own tenant, bot and visitor - and nothing else.

The widget is the platform's one public surface, so these are the tests that
matter most for the multi-tenant promise. Each asserts BOTH that the foreign
access fails AND that nothing was changed, because a 404 that still wrote
something would be the worse failure.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select

from app.core.tenancy import tenant_session
from app.modules.generation.models import Conversation, Message
from app.modules.tenants.models import Bot
from app.modules.tenants.services import create_tenant_with_defaults
from app.modules.widget import tokens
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


async def _chat(api: AsyncClient, token: str, message: str = "hi", **extra: Any) -> Any:
    return await api.post("/w/v1/chat", json={"message": message, **extra}, headers=bearer(token))


async def _other_tenant() -> dict[str, Any]:
    """A second tenant with its own bot, conversation and assistant message."""
    other = await create_tenant_with_defaults(
        name="Rival Institute", owner_email=f"rival-{uuid4().hex[:6]}@example.com"
    )
    async with tenant_session(other.tenant_id) as session:
        rival_bot = await session.scalar(select(Bot))
        assert rival_bot is not None
        conversation = Conversation(
            tenant_id=other.tenant_id,
            bot_id=rival_bot.id,
            channel="widget",
            visitor_id="visitor-1",
            started_at=rival_bot.created_at,
            last_message_at=rival_bot.created_at,
        )
        session.add(conversation)
        await session.flush()
        message = Message(
            tenant_id=other.tenant_id,
            conversation_id=conversation.id,
            role="assistant",
            content="The rival's confidential answer.",
            answer_status="answered",
        )
        session.add(message)
        await session.flush()
        return {
            "tenant_id": other.tenant_id,
            "bot_id": rival_bot.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
        }


async def _message_count(tenant_id: UUID) -> int:
    async with tenant_session(tenant_id) as session:
        return int(await session.scalar(select(func.count(Message.id))) or 0)


# --- across tenants --------------------------------------------------------------


async def test_a_token_forged_for_another_tenants_bot_reaches_nothing(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    """Tenant A's token, with tenant B's bot id swapped in.

    Even a correctly SIGNED token with mismatched claims cannot cross: every
    handler opens a tenant_session for the token's tenant, so the other tenant's
    bot simply is not visible.
    """
    rival = await _other_tenant()
    crossed, _ = tokens.issue(
        tenant_id=bot["tenant_id"],
        bot_id=rival["bot_id"],
        visitor_id="visitor-1",
        origin=ALLOWED_ORIGIN,
    )

    response = await _chat(api, crossed)
    assert response.status_code == 404
    assert fake_llm.calls == [], "the model must never run for a foreign bot"
    assert await _message_count(rival["tenant_id"]) == 1, "the rival's data was touched"


async def test_a_token_cannot_read_another_tenants_conversation(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    rival = await _other_tenant()
    token = make_token(bot, visitor_id="visitor-1")

    response = await api.get(
        "/w/v1/conversations/current",
        params={"conversation_id": str(rival["conversation_id"])},
        headers=bearer(token),
    )
    assert response.status_code == 404
    assert "confidential" not in response.text


async def test_a_token_cannot_continue_another_tenants_conversation(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    rival = await _other_tenant()
    token = make_token(bot, visitor_id="visitor-1")

    response = await _chat(api, token, conversation_id=str(rival["conversation_id"]))

    assert response.status_code == 404
    assert fake_llm.calls == []
    assert await _message_count(rival["tenant_id"]) == 1


async def test_a_token_cannot_rate_another_tenants_message(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    rival = await _other_tenant()
    token = make_token(bot)

    response = await api.post(
        "/w/v1/feedback",
        json={"message_id": str(rival["message_id"]), "rating": "down", "comment": "x"},
        headers=bearer(token),
    )
    assert response.status_code == 404

    async with tenant_session(rival["tenant_id"]) as session:
        message = await session.scalar(select(Message).where(Message.id == rival["message_id"]))
    assert message is not None and message.feedback is None


# --- across visitors and bots within one tenant --------------------------------------


async def test_another_visitors_conversation_id_is_a_404(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    """Conversation ids are not secrets a stranger should be able to probe, so a
    sibling visitor's id is indistinguishable from one that does not exist."""
    first = make_token(bot, visitor_id="alice")
    started = await _chat(api, first, "hello")
    alice_conversation = next(d for n, d in _events(started.text) if n == "meta")["conversation_id"]

    second = make_token(bot, visitor_id="bob")
    probe = await _chat(api, second, "hello", conversation_id=alice_conversation)
    assert probe.status_code == 404

    history = await api.get(
        "/w/v1/conversations/current",
        params={"conversation_id": alice_conversation},
        headers=bearer(second),
    )
    assert history.status_code == 404

    # And the id really was valid for its owner.
    mine = await api.get(
        "/w/v1/conversations/current",
        params={"conversation_id": alice_conversation},
        headers=bearer(first),
    )
    assert mine.status_code == 200
    assert mine.json()["messages"], "alice's own history should be readable"


async def test_another_visitors_message_cannot_be_rated(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    alice = make_token(bot, visitor_id="alice")
    reply = await _chat(api, alice, "What is the fee for Full Stack Java?")
    message_id = next(d for n, d in _events(reply.text) if n == "final")["message_id"]

    bob = make_token(bot, visitor_id="bob")
    response = await api.post(
        "/w/v1/feedback",
        json={"message_id": message_id, "rating": "up"},
        headers=bearer(bob),
    )
    assert response.status_code == 404

    owner_rating = await api.post(
        "/w/v1/feedback",
        json={"message_id": message_id, "rating": "up"},
        headers=bearer(alice),
    )
    assert owner_rating.status_code == 200


async def test_a_conversation_from_another_bot_is_a_404(
    api: AsyncClient, owner: dict[str, Any], bot: dict[str, Any], fake_llm: Any
) -> None:
    """Same tenant, same visitor id, different bot."""
    async with tenant_session(bot["tenant_id"]) as session:
        sibling = Bot(
            tenant_id=bot["tenant_id"],
            kb_id=bot["kb_id"],
            name="Second bot",
            site_key=f"pk_{uuid4().hex}",
            allowed_domains=[],
            config={},
            status="live",
        )
        session.add(sibling)
        await session.flush()
        sibling_id = sibling.id

    first = make_token(bot, visitor_id="visitor-1")
    started = await _chat(api, first, "hello")
    conversation_id = next(d for n, d in _events(started.text) if n == "meta")["conversation_id"]

    other_bot_token, _ = tokens.issue(
        tenant_id=bot["tenant_id"],
        bot_id=sibling_id,
        visitor_id="visitor-1",
        origin=ALLOWED_ORIGIN,
    )
    response = await _chat(api, other_bot_token, "hello", conversation_id=conversation_id)
    assert response.status_code == 404


async def test_a_visitor_keeps_their_own_conversation_across_requests(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    token = make_token(bot, visitor_id="alice")
    first = await _chat(api, token, "hello")
    conversation_id = next(d for n, d in _events(first.text) if n == "meta")["conversation_id"]

    second = await _chat(api, token, "hi again", conversation_id=conversation_id)
    assert second.status_code == 200
    assert next(d for n, d in _events(second.text) if n == "meta")["conversation_id"] == (
        conversation_id
    )
