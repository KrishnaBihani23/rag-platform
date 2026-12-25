"""Part 0.3: signups are throttled per IP.

Every request in this suite arrives from the same client address (httpx's
ASGITransport uses a fixed one), so the counter is shared across the calls below
and reset between tests by the _isolated_redis fixture.
"""

from __future__ import annotations

from httpx import AsyncClient

from app.modules.auth.ratelimit import MAX_SIGNUPS_PER_IP
from tests.auth.helpers import PASSWORD


async def _signup(api: AsyncClient, headers: dict[str, str], n: int) -> int:
    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": f"Owner {n}",
            "email": f"bulk-signup-{n}@example.com",
            "password": PASSWORD,
            "institute_name": f"Institute {n}",
        },
        headers=headers,
    )
    return response.status_code


async def test_signups_from_one_ip_are_capped(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    for n in range(MAX_SIGNUPS_PER_IP):
        assert await _signup(api, origin_headers, n) == 201, f"signup {n} should have succeeded"

    # The one past the limit is refused, in the standard error shape.
    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": "One Too Many",
            "email": "one-too-many@example.com",
            "password": PASSWORD,
            "institute_name": "Overflow Institute",
        },
        headers=origin_headers,
    )
    assert response.status_code == 429
    body = response.json()
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == "http_error"
    assert "too many" in body["error"]["message"].lower()


async def test_a_failed_signup_still_counts_towards_the_limit(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    """A duplicate-email signup is refused with 409 but still did the work the
    limit exists to protect, so it must not be free to repeat."""
    assert await _signup(api, origin_headers, 0) == 201

    for _ in range(MAX_SIGNUPS_PER_IP - 1):
        assert await _signup(api, origin_headers, 0) == 409

    assert await _signup(api, origin_headers, 0) == 429
