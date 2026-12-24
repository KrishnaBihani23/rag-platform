"""CSRF/Origin enforcement, cross-tenant API behaviour, and client-supplied
tenant hints being ignored."""

from __future__ import annotations

from uuid import uuid4

from httpx import AsyncClient

from tests.auth.helpers import PASSWORD, signup


async def test_post_with_wrong_origin_is_403(api: AsyncClient) -> None:
    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": "Evil Owner",
            "email": "evil@example.com",
            "password": PASSWORD,
            "institute_name": "Evil Institute",
        },
        headers={"Origin": "http://evil.example.com"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden_origin"


async def test_post_without_origin_is_403(api: AsyncClient) -> None:
    response = await api.post(
        "/api/v1/auth/login", json={"email": "a@example.com", "password": PASSWORD}
    )
    assert response.status_code == 403


async def test_post_with_correct_origin_is_allowed(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    body = await signup(api, origin_headers, email="good-origin@example.com")
    assert body["user"]["email"] == "good-origin@example.com"


async def test_get_requests_do_not_require_origin(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="get-noorigin@example.com")
    response = await api.get("/api/v1/auth/me")
    assert response.status_code == 200


async def test_cross_tenant_bot_access_returns_404(
    api: AsyncClient, origin_headers: dict[str, str], tenant_b_bot_id: str
) -> None:
    await signup(api, origin_headers, email="tenant-a@example.com", institute_name="Institute A")

    response = await api.get(f"/api/v1/bots/{tenant_b_bot_id}")
    assert response.status_code == 404, "another tenant's bot must be indistinguishable from absent"
    assert response.json()["error"]["code"] == "not_found"


async def test_bot_list_never_includes_another_tenants_bots(
    api: AsyncClient, origin_headers: dict[str, str], tenant_b_bot_id: str
) -> None:
    await signup(api, origin_headers, email="tenant-a2@example.com", institute_name="Institute A2")

    response = await api.get("/api/v1/bots")
    assert response.status_code == 200
    bot_ids = {bot["id"] for bot in response.json()}
    assert tenant_b_bot_id not in bot_ids
    assert len(bot_ids) == 1, "a fresh tenant has exactly its own default bot"


async def test_switch_to_a_tenant_without_membership_returns_404(
    api: AsyncClient, origin_headers: dict[str, str], tenant_b_id: str
) -> None:
    await signup(api, origin_headers, email="tenant-a3@example.com", institute_name="Institute A3")

    response = await api.post(
        "/api/v1/auth/switch-tenant", json={"tenant_id": tenant_b_id}, headers=origin_headers
    )
    assert response.status_code == 404

    unknown = await api.post(
        "/api/v1/auth/switch-tenant", json={"tenant_id": str(uuid4())}, headers=origin_headers
    )
    assert unknown.status_code == 404


async def test_client_supplied_tenant_hints_are_ignored(
    api: AsyncClient, origin_headers: dict[str, str], tenant_b_id: str
) -> None:
    """A header or query param naming another tenant must not change anything:
    the tenant comes only from the server-side session row."""
    await signup(api, origin_headers, email="tenant-a4@example.com", institute_name="Institute A4")

    baseline = (await api.get("/api/v1/tenant")).json()

    spoofed_header = await api.get("/api/v1/tenant", headers={"X-Tenant-ID": tenant_b_id})
    assert spoofed_header.status_code == 200
    assert spoofed_header.json()["id"] == baseline["id"]

    spoofed_query = await api.get(f"/api/v1/tenant?tenant_id={tenant_b_id}")
    assert spoofed_query.status_code == 200
    assert spoofed_query.json()["id"] == baseline["id"]

    spoofed_bots = await api.get("/api/v1/bots", headers={"X-Tenant-ID": tenant_b_id})
    assert {bot["id"] for bot in spoofed_bots.json()} == {
        bot["id"] for bot in (await api.get("/api/v1/bots")).json()
    }


async def test_tenant_scoped_reads_require_authentication(api: AsyncClient) -> None:
    for path in ("/api/v1/tenant", "/api/v1/bots", "/api/v1/knowledge-bases"):
        response = await api.get(path)
        assert response.status_code == 401, path
