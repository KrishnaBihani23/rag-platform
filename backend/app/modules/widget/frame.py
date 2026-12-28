"""The iframe document, the loader script, and the widget's static assets.

Served under /w/ (no version prefix) because these are documents and files, not
an API: the loader's URL is pasted into customers' HTML and must never change.

THE CSP IS THE SECURITY HERE. The frame holds a chat panel that renders model
output and crawled source titles - text whose provenance is a web page somebody
else controls. The widget builds DOM nodes rather than setting innerHTML, so an
injected <script> is inert text already; the CSP is the second line, for the case
where that is got wrong somewhere.

`frame-ancestors` is the one directive that is per-bot: it names exactly the
origins that bot allows, so even a leaked site key cannot be framed into an
attacker's page. It is also the only clickjacking defence that works here -
X-Frame-Options cannot express a list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import structlog
from fastapi import APIRouter, Header, HTTPException, Response, status
from fastapi.responses import FileResponse, HTMLResponse

from app.core.config import get_settings
from app.modules.widget.service import UnknownBot, resolve

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/w", tags=["widget"])

# Where the built widget and loader land. Written by `npm run build` in widget/.
STATIC_DIR = Path(__file__).resolve().parents[3] / "static" / "widget"

# The loader is cached hard because its URL is in customers' HTML and its content
# is versioned by what it fetches, not by itself. The frame is not cached,
# because it carries a per-bot CSP.
LOADER_CACHE_SECONDS = 600


def _security_headers(frame_ancestors: str) -> dict[str, str]:
    """The frame's headers.

    `style-src` includes 'unsafe-inline' because the panel's accent colour is the
    customer's configured hex value and is applied as an inline style. The
    alternative - a per-request nonce or a generated stylesheet - buys little
    here: the only inline styles are ones this app writes, the colour is
    validated as a hex triple before it is stored, and script-src stays strict,
    which is where injection would actually matter.
    """
    return {
        "Content-Security-Policy": "; ".join(
            [
                "default-src 'self'",
                "script-src 'self'",
                "style-src 'self' 'unsafe-inline'",
                "img-src 'self' data:",
                "connect-src 'self'",
                "base-uri 'none'",
                "form-action 'none'",
                "object-src 'none'",
                f"frame-ancestors {frame_ancestors}",
            ]
        ),
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        # The panel needs none of these, and a widget on a stranger's page should
        # not be able to ask for them.
        "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
        "Cache-Control": "no-store",
    }


_NOT_FOUND_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Not found</title></head>
<body style="font:14px system-ui;padding:16px;color:#334155">
This chat assistant is not available.
</body></html>"""


@router.get("/frame/{site_key}", response_class=HTMLResponse)
async def widget_frame(site_key: str) -> Response:
    """The iframe document for one bot.

    A minimal shell: the bundle does everything. The site key is baked into the
    page rather than passed in a query string so it survives a reload, and it is
    not a secret - it is in the customer's HTML already.
    """
    try:
        bot = await resolve(site_key)
    except UnknownBot:
        return HTMLResponse(
            _NOT_FOUND_PAGE,
            status_code=status.HTTP_404_NOT_FOUND,
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
        )

    settings = get_settings()
    # Exactly the bot's own origins, plus the dashboard so the Preview pane can
    # frame a draft bot. 'none' when a bot has no domains yet: an unconfigured
    # bot is embeddable nowhere, which is the safe end of the trade.
    ancestors = [entry.canonical for entry in bot.allowed if not entry.wildcard]
    ancestors += [f"https://*.{entry.host}" for entry in bot.allowed if entry.wildcard]
    if settings.dashboard_origin:
        ancestors.append(settings.dashboard_origin)
    frame_ancestors = " ".join(dict.fromkeys(ancestors)) or "'none'"

    body = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{bot.config.display_name or bot.institute_name} chat</title>
<link rel="stylesheet" href="/w/static/widget.css">
</head>
<body data-site-key="{site_key}" data-api="">
<div id="root"></div>
<script src="/w/static/widget.js"></script>
</body>
</html>"""
    return HTMLResponse(body, headers=_security_headers(frame_ancestors))


@router.get("/loader.js")
async def widget_loader() -> Response:
    """The script a customer pastes into their page.

    Served with a permissive CORS header because it is fetched as a <script> from
    every customer domain, and it contains nothing but public code.
    """
    path = STATIC_DIR / "loader.js"
    if not path.exists():
        logger.error("widget_loader_missing", path=str(path))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Widget loader not built."
        )
    return FileResponse(
        path,
        media_type="application/javascript",
        headers={
            "Cache-Control": f"public, max-age={LOADER_CACHE_SECONDS}",
            "Access-Control-Allow-Origin": "*",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/static/{filename}")
async def widget_static(filename: str) -> Response:
    """The built widget bundle and its stylesheet.

    Only ever loaded by our own frame, so no CORS header. The filename is matched
    against a fixed set rather than joined onto a path - a widget asset route is
    exactly where a traversal bug would otherwise live.
    """
    allowed = {
        "widget.js": "application/javascript",
        "widget.css": "text/css",
        "loader.js": "application/javascript",
    }
    media_type = allowed.get(filename)
    if media_type is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")

    path = STATIC_DIR / filename
    if not path.exists():
        logger.error("widget_asset_missing", filename=filename)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    return FileResponse(
        path,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=600",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.options("/frame/{site_key}")
async def frame_preflight(
    site_key: str, origin: Annotated[str | None, Header()] = None
) -> Response:
    del site_key, origin
    return Response(status_code=204)
