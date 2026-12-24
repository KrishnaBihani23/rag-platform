"""Signup/login helpers for the auth tests. Not a test module itself."""

from __future__ import annotations

from typing import Any

from httpx import AsyncClient

PASSWORD = "correct-horse-battery"


async def signup(
    api: AsyncClient,
    origin_headers: dict[str, str],
    *,
    email: str,
    institute_name: str = "Test Institute",
    full_name: str = "Test Owner",
    password: str = PASSWORD,
) -> dict[str, Any]:
    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": full_name,
            "email": email,
            "password": password,
            "institute_name": institute_name,
        },
        headers=origin_headers,
    )
    assert response.status_code == 201, response.text
    return dict(response.json())


def session_cookie(api: AsyncClient) -> str | None:
    return api.cookies.get("rs_session")
