"""Housekeeping for the two global auth tables.

Neither table is ever read after the rows below become eligible for deletion, so
this is pure garbage collection - but it is worth doing: both grow with every
login and every verification email, and a session table that keeps years of
revoked rows is both a needless disclosure risk (ip, user_agent) and a slowly
rotting index.

Sessions are kept for a grace period after they stop being usable rather than
deleted the moment they expire: a recently revoked or expired session is useful
when investigating "was I logged out?" reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, or_
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.auth.models import EmailVerificationToken, UserSession

# How long a dead session row is kept for after it stops being usable.
SESSION_RETENTION = timedelta(days=7)


@dataclass(frozen=True)
class CleanupResult:
    sessions_deleted: int
    verification_tokens_deleted: int


async def cleanup_expired_auth_rows(
    session: AsyncSession, *, now: datetime | None = None
) -> CleanupResult:
    """Deletes dead session rows and spent verification tokens.

    `now` is injectable so tests can age rows without sleeping.
    """
    moment = now or datetime.now(UTC)
    cutoff = moment - SESSION_RETENTION

    sessions = await session.execute(
        delete(UserSession).where(
            or_(
                UserSession.expires_at < cutoff,
                UserSession.revoked_at.is_not(None) & (UserSession.revoked_at < cutoff),
            )
        )
    )

    # No grace period here: a used token can never be used again (verify_email
    # rejects it), and an expired one is equally dead.
    tokens = await session.execute(
        delete(EmailVerificationToken).where(
            or_(
                EmailVerificationToken.used_at.is_not(None),
                EmailVerificationToken.expires_at < moment,
            )
        )
    )

    return CleanupResult(
        sessions_deleted=sessions.rowcount or 0,
        verification_tokens_deleted=tokens.rowcount or 0,
    )
