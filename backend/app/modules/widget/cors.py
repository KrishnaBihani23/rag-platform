"""CORS headers on every /w/v1 response, errors included.

The handlers set CORS headers on their success paths, but an exception raised
before the response is built - a 401 for a bad token, a 429, the 503 for an
exhausted quota - is rendered by the app's error handler, which knows nothing
about the widget. Without this, those responses reach the browser with no
Access-Control-Allow-Origin and the browser hides them: the visitor sees "you
appear to be offline" instead of "please wait a moment", which is a different
and wrong message.

Same-origin in development (the API serves the frame), so this only shows up
once the widget and the API are on separate hostnames - which is the production
layout, and exactly when nobody is looking.

Pure ASGI rather than BaseHTTPMiddleware: it must not buffer a streamed answer.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.core.config import get_settings

# Endpoints that manage their own CORS: /session reflects the embedding site's
# origin only when it is allowed for that bot, and the public config and asset
# endpoints are readable from anywhere by design.
_SELF_MANAGED = ("/w/v1/session", "/w/v1/config/", "/w/v1/assets/")


class WidgetErrorCORS:
    def __init__(self, app: Callable[..., Any]) -> None:
        self._app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if (
            scope.get("type") != "http"
            or not path.startswith("/w/v1/")
            or path.startswith(_SELF_MANAGED)
        ):
            await self._app(scope, receive, send)
            return

        origin = get_settings().widget_origin.encode()

        async def send_with_cors(message: Any) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                if not any(name.lower() == b"access-control-allow-origin" for name, _ in headers):
                    headers.append((b"access-control-allow-origin", origin))
                    headers.append((b"vary", b"Origin"))
                message = {**message, "headers": headers}
            await send(message)

        await self._app(scope, receive, send_with_cors)
