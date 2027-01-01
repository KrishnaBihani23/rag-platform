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
the attack surface. So are the common analytics and advertising hosts: they are
never text, they are frequently slow, and a page is not "loaded" until they
answer.

ONE BROWSER PER CRAWL, NOT PER PAGE. Launching Chromium costs roughly a second
of process start plus a context; doing that for every fallback page was a
measurable part of a 7 s median per page on a real college site. `BrowserSession`
holds one browser and one context for the whole crawl and hands out a fresh PAGE
per URL - a page is cheap, a browser is not. A fresh page each time rather than
reusing one, because a crawled page is untrusted content and must not leave
script timers, service workers or history behind for the next URL.
"""

from __future__ import annotations

import contextlib
import time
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


# Hosts that are only ever analytics, tag managers or advertising. Blocked by name
# because their resource_type is "script" or "xhr", which we otherwise need.
_BLOCKED_HOST_FRAGMENTS = (
    "google-analytics.com",
    "googletagmanager.com",
    "googlesyndication.com",
    "doubleclick.net",
    "googleadservices.com",
    "facebook.net",
    "connect.facebook.com",
    "hotjar.com",
    "clarity.ms",
    "segment.io",
    "mixpanel.com",
    "newrelic.com",
    "nr-data.net",
    "cloudflareinsights.com",
    "tawk.to",
    "crisp.chat",
    "zdassets.com",
)


@dataclass
class BrowserFetchResult:
    html: str
    status_code: int
    final_url: str
    blocked_requests: list[str] = field(default_factory=list)
    duration_ms: int = 0


def _should_block(request: Any) -> bool:
    if request.resource_type in _BLOCKED_RESOURCE_TYPES:
        return True
    host = (urlsplit(request.url).hostname or "").lower()
    return any(fragment in host for fragment in _BLOCKED_HOST_FRAGMENTS)


class BrowserSession:
    """One Chromium, one context, many pages - for the duration of one crawl.

    Opened lazily: most crawls never need a browser at all, and starting one for a
    site that turns out to be server-rendered HTML is a second of pure waste.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._config = settings or get_settings()
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self.pages_rendered = 0
        self.failures = 0
        # Set once the failure streak trips, and never cleared: a site where
        # Chromium times out three times in a row will time out again, and each
        # attempt costs the full timeout.
        self.disabled_reason: str | None = None

    @property
    def enabled(self) -> bool:
        return self._config.crawler_browser_enabled and self.disabled_reason is None

    async def _ensure_context(self) -> Any:
        if self._context is not None:
            return self._context
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - depends on the image
            raise BrowserUnavailable("playwright is not installed in this image") from exc

        self._playwright = await async_playwright().start()
        try:
            self._browser = await self._playwright.chromium.launch(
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
            await self.aclose()
            raise BrowserUnavailable(f"could not start Chromium: {exc}") from exc

        self._context = await self._browser.new_context(
            user_agent=self._config.crawler_user_agent,
            java_script_enabled=True,
            ignore_https_errors=False,
            viewport={"width": 1280, "height": 1024},
        )
        return self._context

    async def fetch(self, url: str) -> BrowserFetchResult:
        """Renders one URL in the shared context.

        Counts consecutive failures and disables itself past the configured streak,
        so one unrenderable site cannot spend the crawl's whole time budget in
        12-second waits.
        """
        if self.disabled_reason is not None:
            raise BrowserUnavailable(self.disabled_reason)
        context = await self._ensure_context()
        try:
            result = await _render(context, url, self._config)
        except Exception:
            self.failures += 1
            if self.failures >= self._config.crawler_browser_failure_streak:
                self.disabled_reason = f"browser_failed_{self.failures}_times_in_a_row"
                logger.info("crawl_browser_disabled", url=url, failures=self.failures)
            raise
        self.failures = 0
        self.pages_rendered += 1
        return result

    async def aclose(self) -> None:
        for closer in (self._context, self._browser):
            if closer is not None:
                with contextlib.suppress(Exception):
                    await closer.close()
        if self._playwright is not None:
            with contextlib.suppress(Exception):
                await self._playwright.stop()
        self._context = self._browser = self._playwright = None


async def fetch_with_browser(url: str, settings: Settings | None = None) -> BrowserFetchResult:
    """Renders `url` in a browser of its own and closes it again.

    Kept for callers that render exactly one page (the "Add a page" endpoint, the
    tests). A crawl uses BrowserSession instead, which amortises the launch.
    """
    session = BrowserSession(settings)
    try:
        return await session.fetch(url)
    finally:
        await session.aclose()


async def _render(context: Any, url: str, config: Settings) -> BrowserFetchResult:
    """One page in an already-open context, with every request screened."""
    # Validate the entry point before opening a page at all. This is the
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
    started = time.monotonic()

    page = await context.new_page()
    try:

        async def screen(route: Any, request: Any) -> None:
            """Applies our own rules to every request Chromium wants to make."""
            if _should_block(request):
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
        # networkidle alone is unreliable on pages with polling or analytics:
        # such a page never goes idle, and waiting the full page timeout for it
        # was most of the browser cost. Two seconds is a ceiling on the settle,
        # not a target - the DOM is already loaded either way.
        with contextlib.suppress(Exception):
            await page.wait_for_load_state("networkidle", timeout=config.crawler_browser_idle_ms)

        html = await page.content()
        return BrowserFetchResult(
            html=html,
            status_code=response.status if response is not None else 0,
            final_url=page.url,
            blocked_requests=blocked,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
    finally:
        with contextlib.suppress(Exception):
            await page.close()
