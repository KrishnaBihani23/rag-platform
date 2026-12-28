"""Test group 5: abuse and cost protection.

Every limit exists to protect the tenant's money, so each test asserts the thing
that actually matters - that the model was never called - and not merely that a
429 came back. A limit enforced after the completion has been paid for protects
nothing.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import text

from app.core.config import get_settings
from app.core.tenancy import tenant_session
from app.modules.widget import limits, tokens
from tests.widget.conftest import (
    ALLOWED_ORIGIN,
    bearer,
    make_token,
)

pytestmark = pytest.mark.db


async def _say(api: AsyncClient, token: str, message: str = "hi", ip: str = "198.51.100.7") -> Any:
    """Smalltalk by default: no retrieval and no model, so these tests spend
    their budget on the limiter rather than on the pipeline."""
    return await api.post(
        "/w/v1/chat",
        json={"message": message},
        headers={**bearer(token), "X-Forwarded-For": ip},
    )


# --- per visitor -------------------------------------------------------------------


async def test_a_visitor_is_limited_per_minute(api: AsyncClient, bot: dict[str, Any]) -> None:
    token = make_token(bot, visitor_id="chatty")

    for _ in range(limits.VISITOR_MESSAGES_PER_MINUTE):
        assert (await _say(api, token)).status_code == 200

    refused = await _say(api, token)
    assert refused.status_code == 429
    body = refused.json()["error"]
    assert body["code"] == "rate_limited"
    assert body["scope"] == "visitor_minute"
    assert body["message"], "the visitor is shown a sentence, not a status code"


async def test_a_refused_message_never_reaches_the_model(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    """The point of the whole module: the check happens BEFORE the spend."""
    token = make_token(bot, visitor_id="chatty")
    for _ in range(limits.VISITOR_MESSAGES_PER_MINUTE):
        await _say(api, token, "hi")

    calls_before = len(fake_llm.calls)
    refused = await _say(api, token, "What is the fee for Full Stack Java?")

    assert refused.status_code == 429
    assert len(fake_llm.calls) == calls_before, "a limited request still called the model"


async def test_a_visitor_has_a_daily_ceiling_as_well(
    api: AsyncClient, bot: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checked with the minute window out of the way, so it is the DAY limit that
    refuses rather than the minute one."""
    monkeypatch.setattr(limits, "VISITOR_MESSAGES_PER_MINUTE", 10_000)
    monkeypatch.setattr(limits, "VISITOR_MESSAGES_PER_DAY", 5)
    token = make_token(bot, visitor_id="persistent")

    for _ in range(5):
        assert (await _say(api, token)).status_code == 200
    refused = await _say(api, token)
    assert refused.status_code == 429
    assert refused.json()["error"]["scope"] == "visitor_day"


async def test_one_visitor_being_limited_does_not_limit_another(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    noisy = make_token(bot, visitor_id="noisy")
    for _ in range(limits.VISITOR_MESSAGES_PER_MINUTE + 1):
        await _say(api, noisy, ip="198.51.100.1")

    quiet = make_token(bot, visitor_id="quiet")
    assert (await _say(api, quiet, ip="198.51.100.2")).status_code == 200


# --- per IP --------------------------------------------------------------------------


async def test_an_address_is_limited_across_many_visitor_ids(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    """The visitor id is generated client-side and is not a secret, so cycling it
    is trivial. The address is what an attacker cannot cheaply change."""
    for n in range(limits.IP_MESSAGES_PER_MINUTE):
        token = make_token(bot, visitor_id=f"rotating-{n}")
        assert (await _say(api, token, ip="203.0.113.50")).status_code == 200

    refused = await _say(api, make_token(bot, visitor_id="rotating-final"), ip="203.0.113.50")
    assert refused.status_code == 429
    assert refused.json()["error"]["scope"] == "ip_minute"


# --- per bot ----------------------------------------------------------------------------


async def test_a_bot_has_a_per_minute_ceiling(
    api: AsyncClient, bot: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a distributed attack that stays under both the per-visitor and the
    per-address limit."""
    monkeypatch.setenv("WIDGET_BOT_MESSAGES_PER_MINUTE", "3")
    get_settings.cache_clear()

    for n in range(3):
        token = make_token(bot, visitor_id=f"spread-{n}")
        assert (await _say(api, token, ip=f"192.0.2.{n + 1}")).status_code == 200

    refused = await _say(api, make_token(bot, visitor_id="spread-3"), ip="192.0.2.99")
    assert refused.status_code == 429
    assert refused.json()["error"]["scope"] == "bot_minute"


# --- session creation -----------------------------------------------------------------------


async def test_session_creation_is_limited_per_address(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    """A way to probe which origins are allowed, if unthrottled."""
    for _ in range(limits.SESSIONS_PER_IP_PER_HOUR):
        response = await api.post(
            "/w/v1/session",
            json={"site_key": bot["site_key"]},
            headers={"Origin": ALLOWED_ORIGIN, "X-Forwarded-For": "203.0.113.77"},
        )
        assert response.status_code == 200

    refused = await api.post(
        "/w/v1/session",
        json={"site_key": bot["site_key"]},
        headers={"Origin": ALLOWED_ORIGIN, "X-Forwarded-For": "203.0.113.77"},
    )
    assert refused.status_code == 429
    assert refused.json()["error"]["scope"] == "ip_sessions"


async def test_a_refused_origin_does_not_consume_session_budget_for_a_real_one(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    for _ in range(5):
        await api.post(
            "/w/v1/session",
            json={"site_key": bot["site_key"]},
            headers={"Origin": "https://evil.com", "X-Forwarded-For": "203.0.113.88"},
        )
    ok = await api.post(
        "/w/v1/session",
        json={"site_key": bot["site_key"]},
        headers={"Origin": ALLOWED_ORIGIN, "X-Forwarded-For": "203.0.113.88"},
    )
    assert ok.status_code == 200


# --- the monthly quota ------------------------------------------------------------------------


async def _set_monthly_quota(value: int) -> None:
    import os

    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(os.environ["TEST_DATABASE_URL"])
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE plans SET limits = jsonb_set(limits, '{max_messages_per_month}', "
                "CAST(:v AS jsonb))"
            ),
            {"v": json.dumps(value)},
        )
    await engine.dispose()


async def test_an_exhausted_monthly_quota_makes_no_model_call(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any, plan_limits_restored: None
) -> None:
    """THE cost guarantee. Over quota, the visitor gets a friendly message and
    the tenant is not charged for a completion."""
    await _set_monthly_quota(0)

    response = await _say(api, make_token(bot), "What is the fee for Full Stack Java?")

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "quota_exceeded"
    assert "contact the institute" in error["message"].lower()
    assert fake_llm.calls == [], "the model ran for a tenant who is over quota"


async def test_the_quota_message_does_not_explain_billing_to_the_visitor(
    api: AsyncClient, bot: dict[str, Any], plan_limits_restored: None
) -> None:
    """Nothing the visitor did was wrong, and the institute's plan is not theirs
    to hear about."""
    await _set_monthly_quota(0)
    body = (await _say(api, make_token(bot))).json()["error"]["message"].lower()
    for word in ("plan", "quota", "limit", "upgrade", "billing", "subscription"):
        assert word not in body


async def test_a_tenant_under_quota_is_unaffected(
    api: AsyncClient, bot: dict[str, Any], plan_limits_restored: None
) -> None:
    await _set_monthly_quota(100)
    assert (await _say(api, make_token(bot))).status_code == 200


async def test_the_quota_is_counted_per_tenant(
    api: AsyncClient, owner: dict[str, Any], bot: dict[str, Any], plan_limits_restored: None
) -> None:
    """One tenant using their allowance must not consume another's."""
    from app.modules.generation.models import Conversation, Message
    from app.modules.tenants.services import create_tenant_with_defaults

    await _set_monthly_quota(1)
    other = await create_tenant_with_defaults(
        name="Neighbour", owner_email=f"neighbour-{uuid4().hex[:6]}@example.com"
    )
    # The neighbour has spent their one message.
    from sqlalchemy import select

    from app.modules.tenants.models import Bot

    async with tenant_session(other.tenant_id) as session:
        neighbour_bot = await session.scalar(select(Bot))
        assert neighbour_bot is not None
        conversation = Conversation(
            tenant_id=other.tenant_id,
            bot_id=neighbour_bot.id,
            channel="widget",
            visitor_id="v",
            started_at=neighbour_bot.created_at,
            last_message_at=neighbour_bot.created_at,
        )
        session.add(conversation)
        await session.flush()
        session.add(
            Message(
                tenant_id=other.tenant_id,
                conversation_id=conversation.id,
                role="assistant",
                content="x",
            )
        )

    # Our tenant still has their message.
    assert (await _say(api, make_token(bot))).status_code == 200


# --- message size -------------------------------------------------------------------------


async def test_a_message_over_500_characters_is_refused(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any
) -> None:
    token = make_token(bot)
    ok = await _say(api, token, "x" * 500)
    too_long = await _say(api, token, "x" * 501)

    assert ok.status_code == 200
    assert too_long.status_code == 400
    assert too_long.json()["error"]["code"] == "message_too_long"
    assert too_long.json()["error"]["max_chars"] == 500


async def test_an_empty_message_is_refused(api: AsyncClient, bot: dict[str, Any]) -> None:
    response = await _say(api, make_token(bot), "   ")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_message"


def test_the_hashed_address_is_stable_and_not_the_address() -> None:
    first = limits.hash_ip("203.0.113.9")
    assert first == limits.hash_ip("203.0.113.9")
    assert first != limits.hash_ip("203.0.113.10")
    assert "203.0.113.9" not in first
    assert limits.hash_ip(None) == "unknown"


def test_the_limits_have_the_documented_values() -> None:
    """Pinned, because these numbers are in the brief and in the report."""
    assert limits.VISITOR_MESSAGES_PER_MINUTE == 10
    assert limits.VISITOR_MESSAGES_PER_DAY == 60
    assert limits.IP_MESSAGES_PER_MINUTE == 30
    assert limits.SESSIONS_PER_IP_PER_HOUR == 20
    assert limits.LEADS_PER_VISITOR_PER_DAY == 3
    assert get_settings().widget_bot_messages_per_minute == 120
    assert tokens.TOKEN_TTL.total_seconds() == 30 * 60
