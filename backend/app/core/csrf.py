"""Origin-based CSRF defence for cookie authentication.

With `SameSite=Lax` cookies the browser already withholds the session cookie from
cross-site POSTs, but Lax is a browser-version-dependent backstop, not a
guarantee. This middleware adds a server-side check that does not rely on the
browser's cookie policy at all: a state-changing request must carry the exact
dashboard Origin.

A MISSING Origin is also rejected. Every browser sends Origin on POST (including
same-origin), so only non-browser clients omit it - and those should be using a
future API-key path, not a session cookie.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


class OriginCheckMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Callable[..., object], allowed_origin: str) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origin = allowed_origin.rstrip("/")

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method in STATE_CHANGING_METHODS:
            origin = request.headers.get("origin")
            if origin is None or origin.rstrip("/") != self._allowed_origin:
                request_id = getattr(request.state, "request_id", "unknown")
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "code": "forbidden_origin",
                            "message": "Request origin is not allowed.",
                            "request_id": request_id,
                        }
                    },
                    headers={"X-Request-ID": request_id},
                )
        return await call_next(request)
