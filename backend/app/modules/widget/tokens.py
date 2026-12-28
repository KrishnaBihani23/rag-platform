"""The widget's session token.

A short-lived bearer token, because the widget runs on somebody else's website
and cannot use a cookie: a cookie would be third-party, blocked by default in
every current browser, and would drag CSRF back into a surface that has
deliberately been built without it.

What the token is for is narrow and worth being explicit about. It says "this
browser, on this origin, is talking to this bot". It is NOT an identity and
grants no access to anything in the dashboard - every /w/v1 handler opens a
tenant_session for the token's tenant and nothing else, so a token for tenant A
cannot reach tenant B even if a handler were written carelessly.

Thirty minutes, because the cost of expiry is one silent refresh and the cost of
a long life is that a token lifted from a page's memory stays useful. The `jti`
is there so a future revocation list has something to key on; nothing revokes
today and pretending otherwise would be worse than saying so.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import jwt

from app.core.config import Settings, UnsafeConfiguration, get_settings

ALGORITHM = "HS256"
TOKEN_TTL = timedelta(minutes=30)
# A refresh is only accepted while the token is still valid, so a tab left open
# overnight has to start a new session rather than extending an old one forever.
MAX_REFRESHES = 48

# The value shipped in .env.example. Refusing it in production is the difference
# between "we sign tokens" and "anybody who has read our repository can sign
# tokens".
DEFAULT_SECRET = "change-me-in-production"


class InvalidToken(Exception):
    """A token that cannot be trusted. The reason is for logs, never for the
    client: telling a caller whether a token was expired, forged or for another
    bot is telling them how to get closer."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class WidgetToken:
    tenant_id: UUID
    bot_id: UUID
    visitor_id: str
    origin: str
    jti: str
    expires_at: datetime
    # Issued by the dashboard for its own preview pane. Preview tokens may talk
    # to a draft bot, which is the one thing a public token may never do.
    preview: bool = False
    refreshes: int = 0


def assert_widget_secret(settings: Settings) -> None:
    """Refuses to start without a real signing secret in production.

    A missing secret would mean unsigned or predictably-signed tokens on a public
    endpoint, which is the whole widget's security gone. Checked at boot because
    the alternative is discovering it from an incident.
    """
    if settings.env.strip().lower() not in {"production", "prod", "staging"}:
        return
    secret = settings.widget_token_secret.strip()
    if not secret or secret == DEFAULT_SECRET:
        raise UnsafeConfiguration(
            "WIDGET_TOKEN_SECRET must be set to a real random value when "
            f"ENV={settings.env!r}. Without it the widget's session tokens are "
            "signed with a value published in .env.example, so anyone could mint "
            'one. Generate with: python -c "import secrets; '
            'print(secrets.token_urlsafe(48))"'
        )


def issue(
    *,
    tenant_id: UUID,
    bot_id: UUID,
    visitor_id: str,
    origin: str,
    preview: bool = False,
    refreshes: int = 0,
    settings: Settings | None = None,
) -> tuple[str, datetime]:
    """Signs a token. Returns it and its expiry."""
    cfg = settings or get_settings()
    now = datetime.now(UTC)
    expires_at = now + TOKEN_TTL
    payload: dict[str, Any] = {
        "tenant_id": str(tenant_id),
        "bot_id": str(bot_id),
        "visitor_id": visitor_id,
        "origin": origin,
        "preview": preview,
        "refreshes": refreshes,
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    return jwt.encode(payload, cfg.widget_token_secret, algorithm=ALGORITHM), expires_at


def decode(raw: str, settings: Settings | None = None) -> WidgetToken:
    """Verifies a token. Raises InvalidToken for anything not trustworthy.

    `algorithms` is pinned to HS256 explicitly. Leaving it open is the classic
    JWT mistake: a library that accepts the token's own `alg` header will accept
    `alg: none`, and then any unsigned token is valid.
    """
    cfg = settings or get_settings()
    try:
        payload = jwt.decode(
            raw,
            cfg.widget_token_secret,
            algorithms=[ALGORITHM],
            options={"require": ["exp", "tenant_id", "bot_id", "visitor_id"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise InvalidToken("expired") from exc
    except jwt.InvalidTokenError as exc:
        raise InvalidToken(f"invalid:{type(exc).__name__}") from exc

    try:
        return WidgetToken(
            tenant_id=UUID(str(payload["tenant_id"])),
            bot_id=UUID(str(payload["bot_id"])),
            visitor_id=str(payload["visitor_id"]),
            origin=str(payload.get("origin") or ""),
            jti=str(payload.get("jti") or ""),
            expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=UTC),
            preview=bool(payload.get("preview", False)),
            refreshes=int(payload.get("refreshes", 0)),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise InvalidToken("malformed_claims") from exc


def bearer(header: str | None) -> str:
    """Pulls the token out of an Authorization header."""
    text = (header or "").strip()
    if not text.lower().startswith("bearer "):
        raise InvalidToken("missing_bearer")
    token = text[7:].strip()
    if not token:
        raise InvalidToken("missing_bearer")
    return token
