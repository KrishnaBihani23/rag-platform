"""Part 0.2: the Origin check applies to the cookie-authenticated API only.

The planned /w/v1 (public widget, called from customer websites) and /v1
(server-to-server, API-key authenticated) surfaces have no ambient credentials
for a CSRF attack to ride on, and an Origin check there would reject every
legitimate call - see app.core.csrf for the full reasoning.
"""

from __future__ import annotations

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.csrf import OriginCheckMiddleware
from app.core.errors import register_exception_handlers
from app.core.middleware import RequestIDMiddleware

_ALLOWED_ORIGIN = "http://localhost:5173"


def _app() -> FastAPI:
    """One POST route per surface, mounted at the real prefixes."""
    app = FastAPI()
    app.add_middleware(OriginCheckMiddleware, allowed_origin=_ALLOWED_ORIGIN)
    app.add_middleware(RequestIDMiddleware)
    register_exception_handlers(app)

    @app.post("/api/v1/dashboard-write")
    async def dashboard_write() -> dict[str, str]:
        return {"surface": "dashboard"}

    @app.post("/w/v1/widget-write")
    async def widget_write() -> dict[str, str]:
        return {"surface": "widget"}

    @app.post("/v1/server-write")
    async def server_write() -> dict[str, str]:
        return {"surface": "server"}

    return app


async def _post(path: str, headers: dict[str, str] | None = None) -> int:
    transport = ASGITransport(app=_app())
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(path, headers=headers or {})
    return response.status_code


async def test_dashboard_post_without_origin_is_rejected() -> None:
    assert await _post("/api/v1/dashboard-write") == 403


async def test_dashboard_post_with_the_dashboard_origin_is_allowed() -> None:
    assert await _post("/api/v1/dashboard-write", {"Origin": _ALLOWED_ORIGIN}) == 200


async def test_widget_prefix_is_not_origin_checked() -> None:
    """/w/v1 is called by JavaScript on the CUSTOMER's domain: their Origin is
    unknowable in advance, and the request carries a site_key rather than a
    cookie."""
    assert await _post("/w/v1/widget-write") == 200
    assert await _post("/w/v1/widget-write", {"Origin": "https://some-institute.example"}) == 200


async def test_server_api_prefix_is_not_origin_checked() -> None:
    """/v1 is server-to-server and API-key authenticated: no browser, no Origin
    header, no cookie to ride on."""
    assert await _post("/v1/server-write") == 200
    assert await _post("/v1/server-write", {"Origin": "https://attacker.example"}) == 200


async def test_a_foreign_origin_is_still_rejected_on_the_dashboard_prefix() -> None:
    assert await _post("/api/v1/dashboard-write", {"Origin": "https://attacker.example"}) == 403
