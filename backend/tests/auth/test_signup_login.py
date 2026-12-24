"""Signup, login, logout, /me, and the login-hardening guarantees."""

from __future__ import annotations

import os

from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.main import app
from app.modules.auth.ratelimit import MAX_FAILED_LOGINS_PER_EMAIL
from tests.auth.helpers import PASSWORD, signup


async def test_signup_sets_cookie_and_me_returns_owner(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    body = await signup(api, origin_headers, email="owner@example.com")

    assert api.cookies.get("rs_session"), "signup must set the session cookie"
    assert body["user"]["email"] == "owner@example.com"
    assert body["user"]["email_verified"] is False

    me = await api.get("/api/v1/auth/me")
    assert me.status_code == 200
    payload = me.json()
    assert payload["user"]["full_name"] == "Test Owner"
    assert payload["active_tenant"]["name"] == "Test Institute"
    assert payload["active_tenant"]["role"] == "owner"
    assert [t["id"] for t in payload["tenants"]] == [payload["active_tenant"]["id"]]


async def test_session_cookie_flags(api: AsyncClient, origin_headers: dict[str, str]) -> None:
    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": "Flag Owner",
            "email": "flags@example.com",
            "password": PASSWORD,
            "institute_name": "Flag Institute",
        },
        headers=origin_headers,
    )
    assert response.status_code == 201
    set_cookie = response.headers["set-cookie"]
    assert "HttpOnly" in set_cookie
    assert "SameSite=lax" in set_cookie.replace("samesite", "SameSite")
    assert "Path=/" in set_cookie


async def test_duplicate_email_returns_409_in_standard_shape(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="dupe@example.com")

    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": "Second Owner",
            "email": "dupe@example.com",
            "password": PASSWORD,
            "institute_name": "Second Institute",
        },
        headers=origin_headers,
    )
    assert response.status_code == 409
    body = response.json()
    assert set(body.keys()) == {"error"}
    assert set(body["error"].keys()) == {"code", "message", "request_id"}


async def test_wrong_password_and_unknown_email_are_indistinguishable(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="known@example.com")

    wrong_password = await api.post(
        "/api/v1/auth/login",
        json={"email": "known@example.com", "password": "definitely-not-it"},
        headers=origin_headers,
    )
    unknown_email = await api.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "definitely-not-it"},
        headers=origin_headers,
    )

    assert wrong_password.status_code == unknown_email.status_code == 401
    assert wrong_password.json()["error"]["message"] == unknown_email.json()["error"]["message"]
    assert wrong_password.json()["error"]["code"] == unknown_email.json()["error"]["code"]


async def test_sixth_failed_login_for_one_email_is_rate_limited(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="throttled@example.com")

    for _ in range(MAX_FAILED_LOGINS_PER_EMAIL):
        response = await api.post(
            "/api/v1/auth/login",
            json={"email": "throttled@example.com", "password": "wrong-password"},
            headers=origin_headers,
        )
        assert response.status_code == 401

    blocked = await api.post(
        "/api/v1/auth/login",
        json={"email": "throttled@example.com", "password": "wrong-password"},
        headers=origin_headers,
    )
    assert blocked.status_code == 429

    # Even the CORRECT password is refused while the window is open.
    still_blocked = await api.post(
        "/api/v1/auth/login",
        json={"email": "throttled@example.com", "password": PASSWORD},
        headers=origin_headers,
    )
    assert still_blocked.status_code == 429


async def test_logout_invalidates_the_cookie(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="logout@example.com")
    stale_cookie = api.cookies.get("rs_session")
    assert stale_cookie

    logout = await api.post("/api/v1/auth/logout", headers=origin_headers)
    assert logout.status_code == 200

    # A fresh client replaying the old cookie must be rejected: the revocation is
    # server-side, not just a cleared browser cookie.
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as replay:
        replay.cookies.set("rs_session", stale_cookie)
        me = await replay.get("/api/v1/auth/me")
    assert me.status_code == 401


async def test_login_after_logout_works(api: AsyncClient, origin_headers: dict[str, str]) -> None:
    await signup(api, origin_headers, email="relogin@example.com")
    await api.post("/api/v1/auth/logout", headers=origin_headers)

    login = await api.post(
        "/api/v1/auth/login",
        json={"email": "relogin@example.com", "password": PASSWORD},
        headers=origin_headers,
    )
    assert login.status_code == 200
    assert login.json()["active_tenant"]["role"] == "owner"


async def test_expired_session_is_rejected(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="expired@example.com")
    assert (await api.get("/api/v1/auth/me")).status_code == 200

    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text("UPDATE user_sessions SET expires_at = now() - interval '1 second'")
            )
    finally:
        await engine.dispose()

    assert (await api.get("/api/v1/auth/me")).status_code == 401


async def test_revoked_session_is_rejected(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="revoked@example.com")
    assert (await api.get("/api/v1/auth/me")).status_code == 200

    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE user_sessions SET revoked_at = now()"))
    finally:
        await engine.dispose()

    assert (await api.get("/api/v1/auth/me")).status_code == 401


async def test_user_sessions_store_only_hashes(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="hashonly@example.com")
    raw_token = api.cookies.get("rs_session")
    assert raw_token

    engine = create_async_engine(os.environ["TEST_MIGRATION_DATABASE_URL"])
    try:
        async with engine.connect() as conn:
            stored = (
                (await conn.execute(text("SELECT token_hash FROM user_sessions"))).scalars().all()
            )
    finally:
        await engine.dispose()

    assert len(stored) == 1
    assert raw_token not in stored, "the raw session token must never be stored"
    assert len(stored[0]) == 64, "expected a sha256 hex digest"


async def test_unauthenticated_me_is_401(api: AsyncClient) -> None:
    response = await api.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert set(response.json()["error"].keys()) == {"code", "message", "request_id"}
