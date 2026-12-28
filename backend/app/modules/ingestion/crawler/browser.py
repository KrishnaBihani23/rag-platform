"""Headless-Chromium fallback for pages whose content is inserted by JavaScript.

Used sparingly: a browser is one to two orders of magnitude more expensive than an
HTTP GET, so it runs only when the HTTP response produced too little text to be a
real page. Many institute sites are React or Wix front-ends whose server response
is an empty <div id="root">, and without this they index as nothing at all.

SSRF INSIDE THE BROWSER is the part that matters. Chromium has its own network
stack: it does not go through safe_fetch, it resolves its own DNS, and a page can
ask it to fetch anything - `fetch('http://169.254.169.254/latest/meta-data/')` from
a script tag would otherwise sail straight past every check in this codebase, and
the result would be visible to the page. So every single request the browser makes,
including the top-level navigation and every XHR, image and script, is screened by
a route handler that applies the SAME validate_url rules and aborts anything that
fails.

Images, fonts, media and stylesheets are blocked outright. That is a performance
decision (they are most of a page's bytes and none of its text) that also shrinks
the attack surface.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import structlog

from app.core.config import Settings, get_settings
from app.modules.ingestion.crawler.safe_fetch import UnsafeUrl, validate_url

logger = structlog.get_logger(__name__)

# Resource types that carry no text. Blocked to save time and bytes.
_BLOCKED_RESOURCE_TYPES = frozenset({"image", "font", "media", "stylesheet", "imageset"})


class BrowserUnavailable(RuntimeError):
    """Playwright or its Chromium build is not installed in this image.

    Expected in the API image, which deliberately does not ship a browser.
    """


@dataclass
class BrowserFetchResult:
    html: str
    status_code: int
    final_url: str
    blocked_requests: list[str] = field(default_factory=list)


async def fetch_with_browser(url: str, settings: Settings | None = None) -> BrowserFetchResult:
    """Renders `url` in Chromium and returns the resulting DOM.

    Concurrency is the caller's business (the crawl runs one browser fetch at a
    time); this function owns one browser for one page and closes it, so a hung
    page cannot leak a process.
    """
    config = settings or get_settings()

    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:  # pragma: no cover - depends on the image
        raise BrowserUnavailable("playwright is not installed in this image") from exc

    # Validate the entry point before starting a browser at all. This is the
    # top-level navigation, so an allowlisted private host is permitted here -
    # and nowhere else in this function.
    validate_url(url, config, allow_private_host=True)

    # Sub-requests are screened with the STRICT rules even when
    # CRAWLER_ALLOW_PRIVATE_HOSTS is on, with one exception: the host of the page
    # being crawled.
    #
    # That flag exists so a test environment can crawl a server on 127.0.0.1. It
    # is not a reason to let an arbitrary page's JavaScript reach arbitrary
    # internal addresses - the page is untrusted content either way, and
    # `fetch('http://169.254.169.254/latest/meta-data/')` must fail in every
    # environment. So the relaxation is scoped to exactly the host we were asked
    # to visit.
    strict = (
        config.model_copy(update={"crawler_allow_private_hosts": False})
        if config.crawler_allow_private_hosts
        else config
    )
    page_host = (urlsplit(url).hostname or "").lower()

    blocked: list[str] = []

    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(
                headless=True,
                args=[
                    # Chromium cannot use a sandbox inside an unprivileged
                    # container; the container IS the sandbox here.
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                ],
            )
        except Exception as exc:  # noqa: BLE001 - missing browser binary, etc.
            raise BrowserUnavailable(f"could not start Chromium: {exc}") from exc

        try:
            context = await browser.new_context(
                user_agent=config.crawler_user_agent,
                java_script_enabled=True,
                ignore_https_errors=False,
                viewport={"width": 1280, "height": 1024},
            )
            page = await context.new_page()

            async def screen(route: Any, request: Any) -> None:
                """Applies our own rules to every request Chromium wants to make."""
                if request.resource_type in _BLOCKED_RESOURCE_TYPES:
                    await route.abort()
                    return
                request_host = (urlsplit(request.url).hostname or "").lower()
                rules = config if request_host == page_host else strict
                # The narrow allowlist applies to the NAVIGATION only - the
                # document we asked Chromium to open, on the host we were asked
                # to crawl. Without this an allowlisted private site cannot load
                # at all, because Chromium routes the main document through this
                # handler like everything else.
                #
                # It is withheld from every other request. A stylesheet or an XHR
                # is something the page's own JavaScript asked for, and the
                # allowlist exists to let US crawl a host, not to let a crawled
                # page reach private addresses through us.
                navigation = request.resource_type == "document" and request_host == page_host
                try:
                    validate_url(request.url, rules, allow_private_host=navigation)
                except UnsafeUrl as exc:
                    blocked.append(request.url)
                    logger.warning(
                        "browser_request_blocked",
                        url=request.url,
                        reason=exc.reason,
                        page=url,
                    )
                    await route.abort()
                    return
                await route.continue_()

            # "**/*" so NOTHING escapes the handler - not the navigation, not an
            # XHR, not a dynamically injected script.
            await page.route("**/*", screen)

            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=config.crawler_browser_timeout_ms,
            )
            # A short settle for content that arrives just after DOMContentLoaded.
            # networkidle alone is unreliable on pages with polling or analytics.
            # A page with polling or analytics never goes idle; that is fine, the
            # DOM is already loaded.
            with contextlib.suppress(Exception):
                await page.wait_for_load_state(
                    "networkidle", timeout=min(5000, config.crawler_browser_timeout_ms)
                )

            html = await page.content()
            return BrowserFetchResult(
                html=html,
                status_code=response.status if response is not None else 0,
                final_url=page.url,
                blocked_requests=blocked,
            )
        finally:
            await browser.close()
