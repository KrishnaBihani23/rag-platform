"""The public widget refuses rather than guesses when its spend guard is down.

This reverses an earlier decision. Failing OPEN was chosen on the reasoning that
the per-tenant monthly quota is enforced against the database anyway, so a Redis
outage would cost a little spend rather than take every customer's chatbot down.

That reasoning was wrong about what the limits protect. /w/v1/chat is
unauthenticated - reachable by anyone who can read a site key out of a public
page - and the per-visitor, per-IP and per-bot limits are the only thing between
that and a paid completion per request. The monthly quota does bound the total,
at the customer's whole monthly allowance, which an attacker can spend in minutes.
A Redis outage is minutes and is visible on a dashboard; somebody's exhausted
month is not recoverable at all.
"""

from __future__ import annotations

from typing import Any

import pytest
from httpx import AsyncClient

from app.modules.widget import limits
from tests.widget.conftest import ALLOWED_ORIGIN, bearer, make_token

pytestmark = pytest.mark.db


class _DeadRedis:
    """A client whose every call fails, as a client with no server does."""

    def pipeline(self) -> Any:
        raise ConnectionError("redis is not reachable")


@pytest.fixture
def redis_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "_client", lambda: _DeadRedis())


async def test_chat_returns_503_and_never_calls_the_model(
    api: AsyncClient, bot: dict[str, Any], fake_llm: Any, redis_is_down: None
) -> None:
    token = make_token(bot)
    response = await api.post(
        "/w/v1/chat",
        json={"message": "What is the fee for Full Stack Java?"},
        headers={**bearer(token), "X-Forwarded-For": "198.51.100.9"},
    )

    assert response.status_code == 503, response.text
    body = response.json()["error"]
    assert body["code"] == "unavailable"
    assert body["message"] == limits.UNAVAILABLE_MESSAGE
    # The whole point: no tokens were spent while the guard was blind.
    assert fake_llm.calls == []


async def test_session_creation_returns_503(
    api: AsyncClient, bot: dict[str, Any], redis_is_down: None
) -> None:
    response = await api.post(
        "/w/v1/session",
        json={"site_key": bot["site_key"]},
        headers={"Origin": ALLOWED_ORIGIN, "X-Forwarded-For": "198.51.100.9"},
    )
    assert response.status_code == 503, response.text
    assert response.json()["error"]["message"] == limits.UNAVAILABLE_MESSAGE


async def test_the_lead_form_returns_503_rather_than_losing_an_enquiry_silently(
    api: AsyncClient, bot: dict[str, Any], redis_is_down: None
) -> None:
    token = make_token(bot, visitor_id="lead-visitor")
    response = await api.post(
        "/w/v1/leads",
        json={"name": "Asha", "phone": "9876543210", "consent": True},
        headers={**bearer(token), "X-Forwarded-For": "198.51.100.9"},
    )
    assert response.status_code == 503, response.text


async def test_the_message_says_what_to_do_and_nothing_about_our_infrastructure() -> None:
    assert "try again in a minute" in limits.UNAVAILABLE_MESSAGE
    for leak in ("redis", "Redis", "503", "rate limit", "internal"):
        assert leak not in limits.UNAVAILABLE_MESSAGE


async def test_a_working_redis_is_unaffected(api: AsyncClient, bot: dict[str, Any]) -> None:
    """The guard rail must not be the thing that breaks the happy path."""
    token = make_token(bot)
    response = await api.post(
        "/w/v1/chat",
        json={"message": "hi"},
        headers={**bearer(token), "X-Forwarded-For": "198.51.100.10"},
    )
    assert response.status_code == 200, response.text


async def test_the_dashboard_keeps_failing_open() -> None:
    """A signed-in customer locked out of their own product to protect them from
    themselves is the worse trade; their requests cost their own quota."""
    import inspect

    from app.modules.auth import ratelimit

    source = inspect.getsource(ratelimit)
    assert "LimitBackendUnavailable" not in source
