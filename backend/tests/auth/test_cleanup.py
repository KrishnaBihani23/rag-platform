"""Part 0.4: cleanup_expired_auth_rows deletes only what is genuinely dead."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from app.modules.auth.cleanup import SESSION_RETENTION, cleanup_expired_auth_rows
from app.modules.auth.models import AppUser, EmailVerificationToken, UserSession
from app.modules.auth.sessions import global_session_factory

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
LONG_AGO = NOW - SESSION_RETENTION - timedelta(days=1)
RECENTLY = NOW - timedelta(minutes=5)


async def _seed() -> None:
    """Six session rows and three token rows spanning every case."""
    async with global_session_factory() as session, session.begin():
        user = AppUser(email="cleanup@example.com", full_name="Cleanup")
        session.add(user)
        await session.flush()

        session.add_all(
            [
                # --- deleted: dead for longer than the retention window ---
                UserSession(
                    user_id=user.id,
                    token_hash="expired-long-ago",
                    expires_at=LONG_AGO,
                    last_seen_at=LONG_AGO,
                ),
                UserSession(
                    user_id=user.id,
                    token_hash="revoked-long-ago",
                    expires_at=NOW + timedelta(days=7),
                    last_seen_at=LONG_AGO,
                    revoked_at=LONG_AGO,
                ),
                # --- kept: still live ---
                UserSession(
                    user_id=user.id,
                    token_hash="live",
                    expires_at=NOW + timedelta(days=7),
                    last_seen_at=RECENTLY,
                ),
                # --- kept: dead, but inside the grace period ---
                UserSession(
                    user_id=user.id,
                    token_hash="expired-recently",
                    expires_at=RECENTLY,
                    last_seen_at=RECENTLY,
                ),
                UserSession(
                    user_id=user.id,
                    token_hash="revoked-recently",
                    expires_at=NOW + timedelta(days=7),
                    last_seen_at=RECENTLY,
                    revoked_at=RECENTLY,
                ),
                # --- tokens ---
                EmailVerificationToken(
                    user_id=user.id,
                    token_hash="token-used",
                    expires_at=NOW + timedelta(hours=1),
                    used_at=RECENTLY,
                ),
                EmailVerificationToken(
                    user_id=user.id,
                    token_hash="token-expired",
                    expires_at=RECENTLY,
                ),
                EmailVerificationToken(
                    user_id=user.id,
                    token_hash="token-pending",
                    expires_at=NOW + timedelta(hours=1),
                ),
            ]
        )


async def test_cleanup_deletes_only_long_dead_sessions_and_spent_tokens() -> None:
    await _seed()

    async with global_session_factory() as session, session.begin():
        result = await cleanup_expired_auth_rows(session, now=NOW)

    assert result.sessions_deleted == 2
    assert result.verification_tokens_deleted == 2

    async with global_session_factory() as session:
        remaining_sessions = set(
            (await session.execute(select(UserSession.token_hash))).scalars().all()
        )
        remaining_tokens = set(
            (await session.execute(select(EmailVerificationToken.token_hash))).scalars().all()
        )

    # Live sessions and those still inside the grace window survive.
    assert remaining_sessions == {"live", "expired-recently", "revoked-recently"}
    # A used or expired token is dead on the spot: no grace period.
    assert remaining_tokens == {"token-pending"}


async def test_cleanup_is_idempotent() -> None:
    await _seed()

    async with global_session_factory() as session, session.begin():
        first = await cleanup_expired_auth_rows(session, now=NOW)
    async with global_session_factory() as session, session.begin():
        second = await cleanup_expired_auth_rows(session, now=NOW)

    assert first.sessions_deleted == 2
    assert second.sessions_deleted == 0
    assert second.verification_tokens_deleted == 0


async def test_cleanup_on_an_empty_database_deletes_nothing() -> None:
    async with global_session_factory() as session, session.begin():
        result = await cleanup_expired_auth_rows(session, now=NOW)
    assert result.sessions_deleted == 0
    assert result.verification_tokens_deleted == 0

    async with global_session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(UserSession)) == 0
