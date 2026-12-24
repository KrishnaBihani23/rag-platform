"""Email verification: single use, expiry, and the console mail backend."""

from __future__ import annotations

import hashlib
import os
import secrets
from datetime import UTC, datetime, timedelta

import structlog
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.modules.auth.mail import ConsoleMailSender, build_verification_url
from tests.auth.helpers import signup


async def _issue_token_for_single_user(*, expired: bool = False) -> str:
    """Inserts a verification token directly so the test knows the raw value -
    the API only ever hands the raw token to the mail backend."""
    raw = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    expires_at = datetime.now(UTC) + (timedelta(hours=-1) if expired else timedelta(hours=24))

    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.begin() as conn:
            user_id = (await conn.execute(text("SELECT id FROM app_users LIMIT 1"))).scalar_one()
            await conn.execute(
                text(
                    "INSERT INTO email_verification_tokens (user_id, token_hash, expires_at) "
                    "VALUES (:uid, :hash, :exp)"
                ),
                {"uid": user_id, "hash": token_hash, "exp": expires_at},
            )
    finally:
        await engine.dispose()
    return raw


async def test_verification_token_works_once_then_fails(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="verify@example.com")
    assert (await api.get("/api/v1/auth/me")).json()["user"]["email_verified"] is False

    raw_token = await _issue_token_for_single_user()

    first = await api.post(
        "/api/v1/auth/verify-email", json={"token": raw_token}, headers=origin_headers
    )
    assert first.status_code == 200
    assert (await api.get("/api/v1/auth/me")).json()["user"]["email_verified"] is True

    second = await api.post(
        "/api/v1/auth/verify-email", json={"token": raw_token}, headers=origin_headers
    )
    assert second.status_code == 400, "a used token must not verify a second time"


async def test_expired_verification_token_fails(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="verify-expired@example.com")
    raw_token = await _issue_token_for_single_user(expired=True)

    response = await api.post(
        "/api/v1/auth/verify-email", json={"token": raw_token}, headers=origin_headers
    )
    assert response.status_code == 400
    assert (await api.get("/api/v1/auth/me")).json()["user"]["email_verified"] is False


async def test_unknown_verification_token_fails(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    response = await api.post(
        "/api/v1/auth/verify-email", json={"token": "not-a-real-token"}, headers=origin_headers
    )
    assert response.status_code == 400


async def test_verification_tokens_are_stored_hashed(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="verify-hash@example.com")

    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.connect() as conn:
            hashes = (
                (await conn.execute(text("SELECT token_hash FROM email_verification_tokens")))
                .scalars()
                .all()
            )
    finally:
        await engine.dispose()

    assert len(hashes) == 1, "signup should have issued exactly one verification token"
    assert len(hashes[0]) == 64, "expected a sha256 hex digest, not a raw token"


async def test_resend_verification_is_rate_limited(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="resend@example.com")

    statuses = []
    for _ in range(5):
        response = await api.post("/api/v1/auth/resend-verification", headers=origin_headers)
        statuses.append(response.status_code)

    assert 200 in statuses
    assert 429 in statuses, f"resend should eventually throttle, got {statuses}"


async def test_console_mail_backend_logs_the_link() -> None:
    sender = ConsoleMailSender()
    url = build_verification_url("http://localhost:5173", "tok-123")
    assert url == "http://localhost:5173/verify-email?token=tok-123"

    with structlog.testing.capture_logs() as logs:
        await sender.send_verification_email(to_email="dev@example.com", verification_url=url)

    assert any(entry["event"] == "email_verification_link" for entry in logs)
