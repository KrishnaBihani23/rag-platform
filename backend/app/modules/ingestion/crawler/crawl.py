"""Phase 1: discover and fetch every page, recording a reason for each.

The output is rows in `crawl_pages`, each carrying its extracted Blocks. Nothing
is chunked, embedded or indexed here - that is phase 2, and the split is what
makes site-wide boilerplate removal and cross-page deduplication possible at all:
both need to see every page before deciding anything about any one of them.

WHERE THE BLOCKS GO. They are stored in a jsonb column on crawl_pages rather than
in a temp file per job. The deciding factor is that the worker is not guaranteed to
be the same process - or even the same container - for the whole job: a retry, a
restart or a different concurrency slot would leave a temp file stranded, and the
cancel/resume story needs the data to outlive the process. A jsonb column also
gets tenant isolation, backups and the existing cleanup path for free, and the
volume is modest (a few hundred pages of plain text per crawl). The cost is
database size, which is why the column is cleared when a crawl finishes
successfully.

Politeness is deliberate: at most 3 concurrent requests to one domain, never
faster than the crawl delay, and we always stop at the page cap.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import structlog
from bs4 import BeautifulSoup

from app.core.config import Settings, get_settings
from app.modules.ingestion.crawler.browser import BrowserUnavailable, fetch_with_browser
from app.modules.ingestion.crawler.html_extract import (
    extract_html,
    looks_like_empty_shell,
    word_count,
)
from app.modules.ingestion.crawler.robots import RobotsPolicy, load_robots
from app.modules.ingestion.crawler.safe_fetch import (
    FetchError,
    FetchResult,
    UnsafeUrl,
    build_client,
    fetch,
)
from app.modules.ingestion.crawler.sitemap import discover_sitemap_entries
from app.modules.ingestion.crawler.urls import CrawlScope, normalize_url
from app.modules.ingestion.types import Block

logger = structlog.get_logger(__name__)

# Markers that mean "a bot challenge", not "a page". Checked only on 403/503 so a
# page that merely mentions Cloudflare is not mistaken for one.
_CHALLENGE_MARKERS = (
    "just a moment",
    "cf-chl",
    "cf_chl",
    "cf-mitigated",
    "checking your browser",
    "attention required! | cloudflare",
    "/cdn-cgi/challenge-platform",
    "please enable javascript and cookies to continue",
    "__cf_bm",
)

# Retry-After beyond this is not worth waiting for inside one job.
_MAX_RETRY_AFTER_SECONDS = 30.0
_FETCH_ATTEMPTS = 3


@dataclass
class PageRecord:
    """What phase 1 learned about one URL."""

    url: str
    depth: int
    status: str
    discovered_from: str | None = None
    reason: str | None = None
    http_status: int | None = None
    fetch_method: str | None = None
    canonical_url: str | None = None
    content_hash: str | None = None
    etag: str | None = None
    last_modified: str | None = None
    sitemap_lastmod: str | None = None
    title: str | None = None
    # Filled in by phase 2 once the page becomes a document.
    document_id: UUID | None = None
    blocks: list[Block] = field(default_factory=list)
    word_count: int = 0


@dataclass
class CrawlOutcome:
    pages: list[PageRecord]
    linked_documents: list[str]
    discovered: int
    fetched_http: int
    fetched_browser: int
    robots_blocked_all: bool
    crawl_ms: int
    cancelled: bool = False

    def counts_by(self, status: str) -> dict[str, int]:
        return dict(
            Counter(page.reason or "unknown" for page in self.pages if page.status == status)
        )


class _DomainLimiter:
    """At most N requests in flight to one domain, never faster than `delay`.

    The delay is enforced between request STARTS rather than by sleeping after
    each response, so three concurrent workers still honour one shared rhythm.
    """

    def __init__(self, concurrency: int, delay: float) -> None:
        self._semaphore = asyncio.Semaphore(concurrency)
        self._delay = delay
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def __aenter__(self) -> None:
        await self._semaphore.acquire()
        async with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self._delay
        if wait:
            await asyncio.sleep(wait)

    async def __aexit__(self, *exc: object) -> None:
        self._semaphore.release()


def _is_challenge(result: FetchResult) -> bool:
    if result.status_code not in (403, 503, 429):
        return False
    if any(key.startswith("cf-mitigated") for key in result.headers):
        return True
    body = result.content[:8192].decode("utf-8", errors="ignore").lower()
    return any(marker in body for marker in _CHALLENGE_MARKERS)


def _hash_blocks(blocks: list[Block]) -> str:
    """Content hash over the extracted text, not the raw HTML.

    Raw HTML changes on every request on many sites (a CSRF token, a timestamp, a
    rotating advert), which would make every recrawl look like a content change
    and re-embed the whole site. The text is what we actually index.
    """
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block.type.encode())
        digest.update(b"\x1f")
        digest.update(block.text.encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


async def _fetch_with_retries(
    client: httpx.AsyncClient,
    url: str,
    scope: CrawlScope,
    config: Settings,
) -> FetchResult:
    """One page, retrying transient failures and honouring Retry-After."""
    last_error: Exception | None = None

    for attempt in range(_FETCH_ATTEMPTS):
        try:
            result = await fetch(
                client,
                url,
                settings=config,
                same_site_check=scope.is_same_site,
                # This IS the top-level crawl, so an allowlisted private host is
                # permitted here. fetch() withdraws it on any redirect that
                # leaves the host.
                allow_private_host=True,
            )
        except FetchError as exc:
            last_error = exc
            # A timeout is worth another try; "not HTML" or an offsite redirect
            # will be identical next time.
            if exc.reason not in {"timeout", "fetch_failed"} or attempt == _FETCH_ATTEMPTS - 1:
                raise
            await asyncio.sleep(2**attempt)
            continue

        if result.status_code == 429 or 500 <= result.status_code < 600:
            if attempt == _FETCH_ATTEMPTS - 1:
                return result
            delay = float(2**attempt)
            retry_after = result.headers.get("retry-after")
            if retry_after:
                # An HTTP-date Retry-After is not a number; the backoff stands.
                with contextlib.suppress(ValueError):
                    delay = min(float(retry_after), _MAX_RETRY_AFTER_SECONDS)
            logger.info("crawl_retry", url=url, status=result.status_code, sleep_seconds=delay)
            await asyncio.sleep(delay)
            continue

        return result

    if last_error is not None:
        raise last_error
    raise FetchError("fetch_failed", "Could not fetch the page.")


def _extract_links(html: str, page_url: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
            continue
        try:
            links.append(normalize_url(href, base=page_url))
        except Exception:  # noqa: BLE001 - one unparseable href is not an error
            continue
    return links


async def crawl_site(
    scope: CrawlScope,
    max_pages: int,
    *,
    settings: Settings | None = None,
    is_cancelled: Any = None,
    on_page: Any = None,
) -> CrawlOutcome:
    """Discovers and fetches up to `max_pages` pages.

    `is_cancelled` is an async callable checked between pages; `on_page` is an
    async callable invoked with each PageRecord so the caller can persist progress
    while the crawl is still running (the dashboard polls it).
    """
    config = settings or get_settings()
    started = time.monotonic()

    pages: list[PageRecord] = []
    linked_documents: list[str] = []
    seen: set[str] = set()
    fetched_http = 0
    fetched_browser = 0
    cancelled = False

    async def record(page: PageRecord) -> None:
        pages.append(page)
        if on_page is not None:
            await on_page(page)

    client = build_client(config)
    try:
        robots: RobotsPolicy = await load_robots(client, scope.start_url, config)
        limiter = _DomainLimiter(config.crawler_per_domain_concurrency, robots.crawl_delay)

        # --- discovery -------------------------------------------------
        sitemap_entries = await discover_sitemap_entries(
            client, scope.start_url, robots.sitemap_urls, config
        )
        lastmod_by_url = {entry.url: entry.lastmod for entry in sitemap_entries}

        frontier: list[tuple[str, int, str | None]] = []
        if sitemap_entries:
            logger.info("crawl_using_sitemap", entries=len(sitemap_entries))
            for entry in sitemap_entries:
                if scope.is_same_site(entry.url):
                    frontier.append((entry.url, 0, "sitemap"))
            # The start URL may not be in the sitemap; it is always worth having.
            if scope.start_url not in {url for url, _, _ in frontier}:
                frontier.insert(0, (scope.start_url, 0, None))
        else:
            logger.info("crawl_using_bfs")
            frontier.append((scope.start_url, 0, None))

        discovered = len(frontier)
        indexable = 0

        while frontier and indexable < max_pages:
            if is_cancelled is not None and await is_cancelled():
                cancelled = True
                logger.info("crawl_cancelled", fetched=fetched_http + fetched_browser)
                break

            url, depth, from_url = frontier.pop(0)
            url = normalize_url(url)
            if url in seen:
                continue
            seen.add(url)

            if not scope.is_same_site(url):
                continue

            reason = scope.filter_reason(url) or scope.note_query_variant(url)
            if reason:
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="skipped",
                        reason=reason,
                        discovered_from=from_url,
                    )
                )
                continue

            if not robots.can_fetch(url):
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="blocked",
                        reason="robots_disallowed",
                        discovered_from=from_url,
                    )
                )
                continue

            # --- fetch ---------------------------------------------
            try:
                async with limiter:
                    result = await _fetch_with_retries(client, url, scope, config)
            except UnsafeUrl as exc:
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="blocked",
                        reason=exc.reason,
                        discovered_from=from_url,
                    )
                )
                continue
            except FetchError as exc:
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="blocked" if exc.reason == "offsite_redirect" else "failed",
                        reason=exc.reason,
                        discovered_from=from_url,
                    )
                )
                continue

            if _is_challenge(result):
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="blocked",
                        reason="cloudflare_challenge",
                        http_status=result.status_code,
                        discovered_from=from_url,
                    )
                )
                continue

            if result.truncated:
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="skipped",
                        reason="too_large",
                        http_status=result.status_code,
                        discovered_from=from_url,
                    )
                )
                continue

            if result.status_code == 404 or result.status_code == 410:
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="failed",
                        reason="http_404",
                        http_status=result.status_code,
                        discovered_from=from_url,
                    )
                )
                continue
            if result.status_code >= 500:
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="failed",
                        reason="http_5xx",
                        http_status=result.status_code,
                        discovered_from=from_url,
                    )
                )
                continue
            if result.status_code != 200:
                await record(
                    PageRecord(
                        url=url,
                        depth=depth,
                        status="failed",
                        reason=f"http_{result.status_code}",
                        http_status=result.status_code,
                        discovered_from=from_url,
                    )
                )
                continue

            html = result.content.decode("utf-8", errors="replace")
            document = extract_html(html, url)
            fetch_method = "http"
            fetched_http += 1

            # --- browser fallback -----------------------------------
            if config.crawler_browser_enabled and looks_like_empty_shell(
                html, document.blocks, config.crawler_browser_word_threshold
            ):
                try:
                    rendered = await fetch_with_browser(url, config)
                    rendered_document = extract_html(rendered.html, url)
                    if word_count(rendered_document.blocks) > word_count(document.blocks):
                        document = rendered_document
                        html = rendered.html
                        fetch_method = "browser"
                        fetched_browser += 1
                        fetched_http -= 1
                except BrowserUnavailable as exc:
                    logger.info("crawl_browser_unavailable", url=url, error=str(exc))
                except Exception as exc:  # noqa: BLE001 - a browser crash is not fatal
                    logger.warning("crawl_browser_failed", url=url, error=str(exc))

            canonical = str(document.metadata.get("canonical") or "") or None
            if canonical:
                canonical = normalize_url(canonical, base=url)
                # A canonical pointing off-site is a mistake or a hijack attempt;
                # keep our own URL in that case.
                if not scope.is_same_site(canonical):
                    canonical = None

            page = PageRecord(
                url=url,
                depth=depth,
                status="fetched",
                discovered_from=from_url,
                http_status=result.status_code,
                fetch_method=fetch_method,
                canonical_url=canonical or url,
                content_hash=_hash_blocks(document.blocks),
                etag=result.etag,
                last_modified=result.last_modified,
                sitemap_lastmod=lastmod_by_url.get(url),
                title=document.title,
                blocks=document.blocks,
                word_count=word_count(document.blocks),
            )
            await record(page)
            indexable += 1

            # --- new links -------------------------------------------
            if depth < config.crawler_max_depth:
                for link in _extract_links(html, url):
                    if link in seen:
                        continue
                    if not scope.is_same_site(link):
                        continue
                    if scope.is_document_link(link):
                        if (
                            link not in linked_documents
                            and len(linked_documents) < config.crawler_max_linked_files
                        ):
                            linked_documents.append(link)
                        continue
                    if link not in {queued for queued, _, _ in frontier}:
                        frontier.append((link, depth + 1, url))
                        discovered += 1

        robots_blocked_all = bool(pages) and all(
            page.reason == "robots_disallowed" for page in pages
        )

        return CrawlOutcome(
            pages=pages,
            linked_documents=linked_documents,
            discovered=discovered,
            fetched_http=fetched_http,
            fetched_browser=fetched_browser,
            robots_blocked_all=robots_blocked_all,
            crawl_ms=int((time.monotonic() - started) * 1000),
            cancelled=cancelled,
        )
    finally:
        await client.aclose()


def host_for(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()
