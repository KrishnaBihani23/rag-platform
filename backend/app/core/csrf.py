"""Origin-based CSRF defence for cookie authentication.

With `SameSite=Lax` cookies the browser already withholds the session cookie from
cross-site POSTs, but Lax is a browser-version-dependent backstop, not a
guarantee. This middleware adds a server-side check that does not rely on the
browser's cookie policy at all: a state-changing request must carry the exact
dashboard Origin.

A MISSING Origin is also rejected. Every browser sends Origin on POST (including
same-origin), so only non-browser clients omit it - and those should be using a
future API-key path, not a session cookie.

SCOPE: only the cookie-authenticated dashboard API (/api/v1) is checked. CSRF is
specifically an attack on AMBIENT credentials - the browser attaching a cookie to
a request the user did not intend. Two planned surfaces have no ambient
credentials and must therefore NOT be checked:

  * /w/v1 - the public widget endpoints, called by JavaScript running on the
    customer's own website. Their Origin is the customer's domain, which is
    exactly what we cannot predict, and they authenticate with a site_key in the
    request rather than a cookie. Checking Origin here would break every
    embedding site; authorisation there is the site_key plus allowed_domains.
  * /v1 - the server-to-server API, authenticated with an API key in a header.
    A server-side client sends no Origin at all and has no cookie to ride on, so
    the check would reject every legitimate call while preventing nothing.

The prefix list is therefore an allowlist of surfaces that use the session
cookie, not a blanket rule.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

# Path prefixes served with cookie authentication. Keep in step with the prefixes
# mounted in app.main.
COOKIE_AUTH_PREFIXES: tuple[str, ...] = ("/api/v1",)


class OriginCheckMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: Callable[..., object],
        allowed_origin: str,
        protected_prefixes: Sequence[str] = COOKIE_AUTH_PREFIXES,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origin = allowed_origin.rstrip("/")
        self._protected_prefixes = tuple(protected_prefixes)

    def _is_protected(self, path: str) -> bool:
        return path.startswith(self._protected_prefixes)

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method in STATE_CHANGING_METHODS and self._is_protected(request.url.path):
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
