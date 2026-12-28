"""Test group 3: issuing a session token.

The Origin check on POST /w/v1/session is the widget's whole security boundary -
everything downstream trusts the token it hands out - so the refusals are tested
as carefully as the success.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import jwt
import pytest
from httpx import AsyncClient

from app.core.config import Settings, UnsafeConfiguration, get_settings
from app.modules.widget import tokens
from tests.widget.conftest import (
    ALLOWED_ORIGIN,
    bearer,
    make_token,
    seed_bot,
)

pytestmark = pytest.mark.db


async def _session(
    api: AsyncClient, site_key: str, origin: str | None, visitor_id: str | None = None
) -> Any:
    headers = {"Origin": origin} if origin is not None else {}
    return await api.post(
        "/w/v1/session",
        json={"site_key": site_key, "visitor_id": visitor_id},
        headers=headers,
    )


# --- the origin check ---------------------------------------------------------


async def test_an_allowed_origin_receives_a_token(api: AsyncClient, bot: dict[str, Any]) -> None:
    response = await _session(api, bot["site_key"], ALLOWED_ORIGIN, "v-123")

    assert response.status_code == 200
    body = response.json()
    assert body["visitor_id"] == "v-123"
    assert body["bot_id"] == str(bot["bot_id"])

    claims = tokens.decode(body["token"])
    assert claims.tenant_id == bot["tenant_id"]
    assert claims.bot_id == bot["bot_id"]
    assert claims.visitor_id == "v-123"
    assert claims.origin == ALLOWED_ORIGIN
    assert claims.jti
    assert claims.preview is False
    # Thirty minutes, give or take the time the test took.
    remaining = claims.expires_at - datetime.now(UTC)
    assert timedelta(minutes=29) < remaining <= timedelta(minutes=30)


async def test_the_response_reflects_exactly_the_requesting_origin(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    """Reflected, never wildcarded, and never with credentials: the token is for
    the origin that asked and was allowed, and no other page may read it."""
    response = await _session(api, bot["site_key"], ALLOWED_ORIGIN)

    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert response.headers["access-control-allow-origin"] != "*"
    assert "access-control-allow-credentials" not in response.headers
    assert "origin" in response.headers["vary"].lower()


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.com",
        "https://example.com.evil.com",
        "https://evilexample.com",
        "http://example.com",  # wrong scheme
        "https://example.com:8443",  # wrong port
        "null",
        "example.com",  # not an origin at all
    ],
)
async def test_a_wrong_origin_is_refused(
    api: AsyncClient, bot: dict[str, Any], origin: str
) -> None:
    response = await _session(api, bot["site_key"], origin)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "origin_not_allowed"
    # No token, and nothing in the body that says what IS allowed.
    assert "token" not in response.text
    assert "example.com" not in response.json()["error"]["message"]


async def test_a_missing_origin_is_refused(api: AsyncClient, bot: dict[str, Any]) -> None:
    """Not a browser doing a cross-origin POST, and this endpoint exists only for
    that."""
    response = await _session(api, bot["site_key"], None)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "origin_not_allowed"


async def test_a_bot_with_no_allowed_domains_is_embeddable_nowhere(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    unconfigured = await seed_bot(owner, domains=[])
    response = await _session(api, unconfigured["site_key"], ALLOWED_ORIGIN)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "origin_not_allowed"


async def test_www_and_apex_are_equivalent_end_to_end(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    assert (await _session(api, bot["site_key"], "https://example.com")).status_code == 200
    assert (await _session(api, bot["site_key"], "https://www.example.com")).status_code == 200


# --- bot status -----------------------------------------------------------------


async def test_a_draft_bot_is_not_live(api: AsyncClient, owner: dict[str, Any]) -> None:
    draft = await seed_bot(owner, status="draft")
    response = await _session(api, draft["site_key"], ALLOWED_ORIGIN)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "bot_not_live"


async def test_a_disabled_bot_is_a_404_not_a_403(api: AsyncClient, owner: dict[str, Any]) -> None:
    """Whether a disabled bot exists is not a public fact."""
    disabled = await seed_bot(owner, status="disabled")
    response = await _session(api, disabled["site_key"], ALLOWED_ORIGIN)
    assert response.status_code == 404


async def test_an_unknown_site_key_is_the_same_404(api: AsyncClient) -> None:
    """Indistinguishable from a disabled bot, so the endpoint is not an oracle
    for which site keys exist."""
    response = await _session(api, "pk_does_not_exist", ALLOWED_ORIGIN)
    assert response.status_code == 404


# --- the dashboard preview -------------------------------------------------------


async def test_the_preview_token_works_for_a_draft_bot(
    api: AsyncClient,
    origin_headers: dict[str, str],
    owner: dict[str, Any],
    fake_llm: Any,
) -> None:
    """The one way to talk to a draft bot, and it needs a dashboard login."""
    draft = await seed_bot(owner, status="draft")

    issued = await api.post(
        f"/api/v1/bots/{draft['bot_id']}/widget/preview-token", headers=origin_headers
    )
    assert issued.status_code == 200
    preview = issued.json()
    claims = tokens.decode(preview["token"])
    assert claims.preview is True

    chat = await api.post("/w/v1/chat", json={"message": "hi"}, headers=bearer(preview["token"]))
    assert chat.status_code == 200


async def test_a_preview_token_cannot_be_issued_without_a_dashboard_session(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    """The public path has no way to obtain one."""
    anonymous = AsyncClient(transport=api._transport, base_url="http://test")
    try:
        response = await anonymous.post(
            f"/api/v1/bots/{bot['bot_id']}/widget/preview-token",
            headers={"Origin": get_settings().dashboard_origin},
        )
    finally:
        await anonymous.aclose()
    assert response.status_code == 401


async def test_preview_conversations_are_stored_as_playground_not_widget(
    api: AsyncClient,
    origin_headers: dict[str, str],
    owner: dict[str, Any],
    fake_llm: Any,
) -> None:
    """So a customer trying their own bot does not appear in their widget
    analytics as real traffic."""
    from sqlalchemy import select

    from app.core.tenancy import tenant_session
    from app.modules.generation.models import Conversation

    draft = await seed_bot(owner, status="draft")
    token = (
        await api.post(
            f"/api/v1/bots/{draft['bot_id']}/widget/preview-token", headers=origin_headers
        )
    ).json()["token"]
    await api.post("/w/v1/chat", json={"message": "hi"}, headers=bearer(token))

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        channels = (await session.execute(select(Conversation.channel))).scalars().all()
    assert channels == ["playground"]


# --- expiry, refresh and tampering ---------------------------------------------------


async def test_a_valid_token_can_be_refreshed(api: AsyncClient, bot: dict[str, Any]) -> None:
    original = make_token(bot)
    response = await api.post("/w/v1/session/refresh", headers=bearer(original))

    assert response.status_code == 200
    renewed = tokens.decode(response.json()["token"])
    assert renewed.visitor_id == "visitor-1"
    assert renewed.refreshes == 1
    assert renewed.jti != tokens.decode(original).jti


async def test_an_expired_token_is_rejected_and_cannot_be_refreshed(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    """A tab left open overnight must start a new session rather than extending
    an old one forever."""
    expired = jwt.encode(
        {
            "tenant_id": str(bot["tenant_id"]),
            "bot_id": str(bot["bot_id"]),
            "visitor_id": "v",
            "origin": ALLOWED_ORIGIN,
            "exp": int((datetime.now(UTC) - timedelta(minutes=1)).timestamp()),
        },
        get_settings().widget_token_secret,
        algorithm="HS256",
    )
    for path, method in (("/w/v1/session/refresh", "post"), ("/w/v1/conversations/current", "get")):
        response = await getattr(api, method)(path, headers=bearer(expired))
        assert response.status_code == 401, path
        assert response.json()["error"]["code"] == "token_invalid"


async def test_a_token_that_has_been_refreshed_too_often_is_refused(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    token, _ = tokens.issue(
        tenant_id=bot["tenant_id"],
        bot_id=bot["bot_id"],
        visitor_id="v",
        origin=ALLOWED_ORIGIN,
        refreshes=tokens.MAX_REFRESHES,
    )
    response = await api.post("/w/v1/session/refresh", headers=bearer(token))
    assert response.status_code == 401


async def test_a_tampered_token_is_rejected(api: AsyncClient, bot: dict[str, Any]) -> None:
    token = make_token(bot)
    header, payload, signature = token.split(".")

    flipped = signature[:-2] + ("AA" if not signature.endswith("AA") else "BB")
    for bad in (f"{header}.{payload}.{flipped}", f"{header}.{payload}.", "garbage", ""):
        response = await api.get("/w/v1/conversations/current", headers=bearer(bad))
        assert response.status_code == 401, bad


async def test_a_token_signed_with_another_secret_is_rejected(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    forged = jwt.encode(
        {
            "tenant_id": str(bot["tenant_id"]),
            "bot_id": str(bot["bot_id"]),
            "visitor_id": "v",
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
        },
        "an-attackers-secret-that-is-long-enough-to-sign",
        algorithm="HS256",
    )
    response = await api.get("/w/v1/conversations/current", headers=bearer(forged))
    assert response.status_code == 401


async def test_an_unsigned_alg_none_token_is_rejected(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    """The classic JWT mistake: a library that trusts the token's own `alg`
    header accepts `none`, and then any unsigned token is valid."""
    unsigned = jwt.encode(
        {
            "tenant_id": str(bot["tenant_id"]),
            "bot_id": str(bot["bot_id"]),
            "visitor_id": "v",
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
        },
        key=None,  # type: ignore[arg-type]
        algorithm="none",
    )
    response = await api.get("/w/v1/conversations/current", headers=bearer(unsigned))
    assert response.status_code == 401


async def test_a_missing_authorization_header_is_a_401(api: AsyncClient) -> None:
    for path in ("/w/v1/conversations/current",):
        assert (await api.get(path)).status_code == 401


# --- the signing secret -------------------------------------------------------------


def _settings(**overrides: object) -> Settings:
    return get_settings().model_copy(update=overrides)


@pytest.mark.parametrize("env", ["production", "prod", "staging"])
def test_production_refuses_the_published_default_secret(env: str) -> None:
    """With the default, anyone who has read .env.example can mint a token."""
    with pytest.raises(UnsafeConfiguration) as caught:
        tokens.assert_widget_secret(_settings(env=env, widget_token_secret=tokens.DEFAULT_SECRET))
    assert "WIDGET_TOKEN_SECRET" in str(caught.value)


def test_production_refuses_an_empty_secret() -> None:
    with pytest.raises(UnsafeConfiguration):
        tokens.assert_widget_secret(_settings(env="production", widget_token_secret="   "))


def test_production_accepts_a_real_secret() -> None:
    tokens.assert_widget_secret(_settings(env="production", widget_token_secret="x" * 48))


def test_development_tolerates_the_default() -> None:
    tokens.assert_widget_secret(
        _settings(env="development", widget_token_secret=tokens.DEFAULT_SECRET)
    )
