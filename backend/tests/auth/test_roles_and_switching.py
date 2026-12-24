"""require_role on a test-only route, and switching between real memberships."""

from __future__ import annotations

from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.csrf import OriginCheckMiddleware
from app.core.errors import register_exception_handlers
from app.core.middleware import RequestIDMiddleware
from app.modules.auth.deps import Principal, require_role
from app.modules.tenants.services import create_tenant_with_defaults
from tests.auth.helpers import PASSWORD, signup


def _app_with_role_route(*roles: str) -> FastAPI:
    """A throwaway app mounting one guarded route - require_role is for future
    write endpoints, so there is no real route to test it on yet."""
    app = FastAPI()
    app.add_middleware(OriginCheckMiddleware, allowed_origin="http://localhost:5173")
    app.add_middleware(RequestIDMiddleware)
    register_exception_handlers(app)

    # Written as a plain default rather than an Annotated alias: FastAPI resolves
    # annotations against module globals, so a local alias defined in here is
    # invisible to it and the parameter silently becomes a query param (422).
    # B008 is ruff flagging FastAPI's own Depends idiom.
    @app.get("/guarded")
    async def guarded(
        principal: Principal = Depends(require_role(*roles)),  # noqa: B008
    ) -> dict[str, str]:
        return {"role": principal.role or ""}

    return app


async def test_require_role_allows_matching_role(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="role-owner@example.com")
    cookie = api.cookies.get("rs_session")
    assert cookie

    transport = ASGITransport(app=_app_with_role_route("owner", "admin"))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        client.cookies.set("rs_session", cookie)
        response = await client.get("/guarded")

    assert response.status_code == 200
    assert response.json() == {"role": "owner"}


async def test_require_role_rejects_other_roles(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="role-denied@example.com")
    cookie = api.cookies.get("rs_session")
    assert cookie

    transport = ASGITransport(app=_app_with_role_route("viewer"))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        client.cookies.set("rs_session", cookie)
        response = await client.get("/guarded")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


async def test_require_role_rejects_anonymous_callers() -> None:
    transport = ASGITransport(app=_app_with_role_route("owner"))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/guarded")
    assert response.status_code == 401


async def test_switch_tenant_between_two_real_memberships(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    email = "multi-tenant@example.com"
    await signup(api, origin_headers, email=email, institute_name="First Institute")

    # A second tenant owned by the same user: create_tenant_with_defaults reuses
    # the existing app_user when the email matches.
    second = await create_tenant_with_defaults(name="Second Institute", owner_email=email)

    me = (await api.get("/api/v1/auth/me")).json()
    assert len(me["tenants"]) == 2
    first_tenant_id = me["active_tenant"]["id"]

    switched = await api.post(
        "/api/v1/auth/switch-tenant",
        json={"tenant_id": str(second.tenant_id)},
        headers=origin_headers,
    )
    assert switched.status_code == 200
    assert switched.json()["active_tenant"]["id"] == str(second.tenant_id)

    # The switch is server-side state: a plain GET now reports the new tenant.
    assert (await api.get("/api/v1/tenant")).json()["id"] == str(second.tenant_id)
    assert (await api.get("/api/v1/tenant")).json()["id"] != first_tenant_id

    # And the bot list follows the active tenant.
    bots = (await api.get("/api/v1/bots")).json()
    assert {bot["id"] for bot in bots} == {str(second.bot_id)}


async def test_knowledge_bases_endpoint_returns_the_default_kb(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    await signup(api, origin_headers, email="kb-reader@example.com", institute_name="KB Institute")

    response = await api.get("/api/v1/knowledge-bases")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 1
    assert payload[0]["name"] == "KB Institute Knowledge Base"


async def test_login_password_minimum_length_is_enforced_at_signup(
    api: AsyncClient, origin_headers: dict[str, str]
) -> None:
    response = await api.post(
        "/api/v1/auth/signup",
        json={
            "full_name": "Short Password",
            "email": "short@example.com",
            "password": "short",
            "institute_name": "Short Institute",
        },
        headers=origin_headers,
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert PASSWORD  # the valid fixture password is comfortably over the minimum
