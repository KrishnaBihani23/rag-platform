"""Opaque server-side sessions.

Deliberately not JWT: a JWT cannot be revoked before it expires without keeping
server state anyway, and this app needs instant logout plus a server-controlled
active tenant. The cookie carries 256 bits of randomness and nothing else; every
fact about the session (user, active tenant, expiry, revocation) lives in
`user_sessions`, which stores only the token's SHA-256 hash.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import db as db_module
from app.modules.auth.models import UserSession

SESSION_COOKIE_NAME = "rs_session"
SESSION_LIFETIME = timedelta(days=7)
# Sliding expiry, but at most one write per hour per session: without this every
# single request would UPDATE the session row.
SESSION_REFRESH_INTERVAL = timedelta(hours=1)

_TOKEN_BYTES = 32


def generate_session_token() -> str:
    return secrets.token_urlsafe(_TOKEN_BYTES)


def hash_token(token: str) -> str:
    """SHA-256, not argon2: the token is already 256 bits of CSPRNG output, so
    there is nothing to brute-force and lookups must stay index-friendly."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IssuedSession:
    session_id: UUID
    token: str
    expires_at: datetime


async def create_session(
    session: AsyncSession,
    user_id: UUID,
    active_tenant_id: UUID | None,
    ip: str | None = None,
    user_agent: str | None = None,
) -> IssuedSession:
    token = generate_session_token()
    now = datetime.now(UTC)
    expires_at = now + SESSION_LIFETIME

    row = UserSession(
        user_id=user_id,
        token_hash=hash_token(token),
        active_tenant_id=active_tenant_id,
        last_seen_at=now,
        expires_at=expires_at,
        ip=ip,
        user_agent=user_agent,
    )
    session.add(row)
    await session.flush()

    return IssuedSession(session_id=row.id, token=token, expires_at=expires_at)


async def load_valid_session(session: AsyncSession, token: str) -> UserSession | None:
    """Returns the session only if it exists, is unrevoked and is unexpired."""
    row = await session.scalar(
        select(UserSession).where(UserSession.token_hash == hash_token(token))
    )
    if row is None or row.revoked_at is not None:
        return None
    if row.expires_at <= datetime.now(UTC):
        return None
    return row


async def touch_session(session: AsyncSession, row: UserSession) -> None:
    """Slides the expiry window, at most once per SESSION_REFRESH_INTERVAL."""
    now = datetime.now(UTC)
    if now - row.last_seen_at < SESSION_REFRESH_INTERVAL:
        return
    await session.execute(
        update(UserSession)
        .where(UserSession.id == row.id)
        .values(last_seen_at=now, expires_at=now + SESSION_LIFETIME)
    )


async def revoke_session(session: AsyncSession, session_id: UUID) -> None:
    await session.execute(
        update(UserSession)
        .where(UserSession.id == session_id, UserSession.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
    )


async def set_active_tenant(session: AsyncSession, session_id: UUID, tenant_id: UUID) -> None:
    await session.execute(
        update(UserSession).where(UserSession.id == session_id).values(active_tenant_id=tenant_id)
    )


def global_session_factory() -> AsyncSession:
    """Session for the GLOBAL (non-RLS) auth tables. These have no tenant_id and
    no policies, so they are read before any tenant context exists - which is the
    whole point, since the session is what establishes that context.

    Resolved through the module rather than imported directly so that tests which
    repoint app.core.db.async_session_factory at the test database also repoint
    every auth query.
    """
    return db_module.async_session_factory()
