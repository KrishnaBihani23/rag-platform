"""Verifies the 422 and 500 error response shapes against the real exception
handlers, using a test-only FastAPI app + routes (never mounted on the real app)."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import pytest
from fastapi import FastAPI, Query
from httpx import ASGITransport, AsyncClient

from app.core.errors import register_exception_handlers
from app.core.middleware import RequestIDMiddleware


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    register_exception_handlers(app)

    @app.get("/validated")
    async def validated(n: int = Query(...)) -> dict[str, int]:
        return {"n": n}

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("internal detail that must never reach the client")

    return app


@pytest.fixture
async def error_shape_client() -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=_build_test_app(), raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


async def test_validation_error_uses_standard_shape(error_shape_client: AsyncClient) -> None:
    response = await error_shape_client.get("/validated", params={"n": "not-a-number"})
    assert response.status_code == 422
    body = response.json()
    assert set(body.keys()) == {"error"}
    assert set(body["error"].keys()) == {"code", "message", "request_id"}
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]


async def test_unhandled_exception_returns_500_without_leaking_details(
    error_shape_client: AsyncClient,
) -> None:
    response = await error_shape_client.get("/boom")
    assert response.status_code == 500
    body = response.json()
    assert set(body.keys()) == {"error"}
    assert set(body["error"].keys()) == {"code", "message", "request_id"}
    assert body["error"]["code"] == "internal_server_error"
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]

    raw = response.text
    assert "RuntimeError" not in raw
    assert "internal detail" not in raw
    assert "Traceback" not in raw
