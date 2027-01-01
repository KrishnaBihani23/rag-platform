"""Discovering and fetching pages, recording a reason for each.

The output is rows in `crawl_pages`, each carrying its extracted Blocks, plus a
stream of BATCHES handed to the caller as they fill.

THE BATCHES ARE THE POINT. This used to be a strict two-phase design: fetch every
page, then build. The reasoning was sound - site-wide boilerplate removal and
cross-page deduplication both need to see the whole site - but the failure mode
was not survivable. A real crawl of vit.edu fetched 67 pages, the owner cancelled
it because nothing appeared to be happening, and 0 pages were added: every page
of work was thrown away because no page becomes searchable until the last one is
fetched. A worker restart at page 66 would have done the same.

So pages are fetched into batches and the caller indexes each batch as it
arrives. The statistics that need the whole site are handled by sampling the
first pages for a boilerplate fingerprint and running one final pass at the end
(see build.IncrementalBuilder) rather than by delaying all the work.

WHERE THE BLOCKS GO. They are stored in a jsonb column on crawl_pages rather than
in a temp file per job. The deciding factor is that the worker is not guaranteed to
be the same process - or even the same container - for the whole job: a retry, a
restart or a different concurrency slot would leave a temp file stranded, and the
cancel/resume story needs the data to outlive the process. A jsonb column also
gets tenant isolation, backups and the existing cleanup path for free, and the
volume is modest (a few hundred pages of plain text per crawl). The cost is
database size, which is why the column is cleared when a crawl finishes
successfully.

Politeness is deliberate: a small fixed number of concurrent requests to one
domain, never faster than the crawl delay, and we always stop at the page cap.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import heapq
import itertools
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import structlog
from bs4 import BeautifulSoup

from app.core.config import Settings, get_settings
from app.modules.ingestion.crawler.browser import BrowserSession, BrowserUnavailable
from app.modules.ingestion.crawler.contact_facts import extract_contact_lines
from app.modules.ingestion.crawler.html_extract import (
    extract_html,
    looks_like_empty_shell,
    word_count,
)
from app.modules.ingestion.crawler.priority import PRIORITY_CRITICAL, url_priority
from app.modules.ingestion.crawler.robots import RobotsPolicy, load_robots
from app.modules.ingestion.crawler.safe_fetch import (
    DNS_TRANSIENT_REASON,
    FetchError,
    FetchResult,
    UnsafeUrl,
    build_client,
    dns_cache_scope,
    fetch,
)
from app.modules.ingestion.crawler.sitemap import discover_sitemap_entries
from app.modules.ingestion.crawler.urls import (
    CrawlScope,
    document_content_type,
    looks_like_document_url,
    normalize_url,
)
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

# Fetch failures worth another attempt. Everything here is a property of the
# moment, not of the URL: a resolver that said SERVFAIL, a connection that was
# reset, a server that did not answer inside the timeout. `dns_nxdomain` is
# deliberately absent - a name that does not exist will not exist on the third
# try either, and retrying it three times per page is how a typo costs a minute.
TRANSIENT_FETCH_REASONS = frozenset({"timeout", "fetch_failed", DNS_TRANSIENT_REASON})

# Stages reported to the dashboard, in order. Mirrors the CHECK constraint on
# ingestion_jobs.stage (migration 0013); the names are keys, not prose - the
# frontend maps them to the owner's language.
STAGE_QUEUED = "queued"
STAGE_CHECKING_ROBOTS = "checking_robots"
STAGE_READING_SITEMAP = "reading_sitemap"
STAGE_DISCOVERING = "discovering"
STAGE_READING_PAGES = "reading_pages"
STAGE_PROCESSING = "processing"
STAGE_FINISHING = "finishing"
STAGE_DONE = "done"

StageHook = Callable[..., Awaitable[None]]
BatchHook = Callable[[list["PageRecord"]], Awaitable[None]]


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
    # Filled in by the build once the page becomes a document.
    document_id: UUID | None = None
    blocks: list[Block] = field(default_factory=list)
    word_count: int = 0
    # Where the time went. Split because the fixes differ: fetch_ms includes the
    # politeness delay and the network, browser_ms is the Chromium fallback,
    # extract_ms is our own HTML parsing.
    fetch_ms: int = 0
    browser_ms: int = 0
    extract_ms: int = 0
    # Contact-ish lines harvested from the RAW html, before the article extractor
    # removed the footer. See contact_facts.extract_contact_lines: the address an
    # institute repeats on every page is never in `blocks` at all, because
    # dropping footers is exactly what an article extractor is for.
    contact_lines: list[str] = field(default_factory=list)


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
    # Found, in scope, never fetched because the page cap was reached. Recorded as
    # real rows so "Read more pages" can continue from the frontier instead of
    # rediscovering the site, and so Coverage can say how many there were.
    over_limit: int = 0
    start_url_unreachable: bool = False
    browser_disabled_reason: str | None = None

    def counts_by(self, status: str) -> dict[str, int]:
        return dict(
            Counter(page.reason or "unknown" for page in self.pages if page.status == status)
        )

    def timing_percentiles(self) -> dict[str, float]:
        """Median and p90 seconds per fetched page, and the browser's share.

        Reported because "the crawl is slow" is not actionable and "the median
        page costs 6.8 s, of which 5.1 s is the browser fallback" is.
        """
        fetched = [p for p in self.pages if p.fetch_ms or p.browser_ms]
        if not fetched:
            return {}
        totals = sorted((p.fetch_ms + p.browser_ms + p.extract_ms) / 1000 for p in fetched)
        browser_total = sum(p.browser_ms for p in fetched)
        grand_total = sum(p.fetch_ms + p.browser_ms + p.extract_ms for p in fetched) or 1
        return {
            "pages": len(fetched),
            "median_seconds": round(totals[len(totals) // 2], 2),
            "p90_seconds": round(totals[min(len(totals) - 1, int(len(totals) * 0.9))], 2),
            "mean_fetch_ms": round(sum(p.fetch_ms for p in fetched) / len(fetched)),
            "mean_browser_ms": round(browser_total / len(fetched)),
            "mean_extract_ms": round(sum(p.extract_ms for p in fetched) / len(fetched)),
            "browser_share": round(browser_total / grand_total, 3),
            "browser_pages": sum(1 for p in fetched if p.fetch_method == "browser"),
        }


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
                allowed_content_types=None,
                # This IS the top-level crawl, so an allowlisted private host is
                # permitted here. fetch() withdraws it on any redirect that
                # leaves the host.
                allow_private_host=True,
            )
        except UnsafeUrl as exc:
            last_error = exc
            # A resolver that could not answer is a moment, not a verdict. Only a
            # name that does not exist is permanent, and that reason is not in
            # TRANSIENT_FETCH_REASONS.
            if exc.reason not in TRANSIENT_FETCH_REASONS or attempt == _FETCH_ATTEMPTS - 1:
                raise
            logger.info("crawl_retry_dns", url=url, reason=exc.reason, attempt=attempt + 1)
            await asyncio.sleep(2**attempt)
            continue
        except FetchError as exc:
            last_error = exc
            # A timeout is worth another try; "not HTML" or an offsite redirect
            # will be identical next time.
            if exc.reason not in TRANSIENT_FETCH_REASONS or attempt == _FETCH_ATTEMPTS - 1:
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


def _extract_links(html: str, page_url: str) -> list[tuple[str, str]]:
    """(url, anchor text) for every link on the page.

    The anchor text comes back because the priority queue needs it: a site whose
    fee page lives at `/p/4821` gives nothing away in the URL, and "Fee
    Structure 2026-27" in the link text gives away everything.
    """
    soup = BeautifulSoup(html, "lxml")
    links: list[tuple[str, str]] = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
            continue
        try:
            links.append((normalize_url(href, base=page_url), anchor.get_text(" ", strip=True)))
        except Exception:  # noqa: BLE001 - one unparseable href is not an error
            continue
    return links


def _embedded_document_url(html: str, page_url: str) -> str | None:
    """The PDF a viewer page embeds, if it embeds exactly one.

    A `view.php?id=x` that returns HTML is usually a wrapper around
    `<iframe src="uploads/x.pdf">`. Following that src once turns a page we
    cannot read into a document we can. Only the first match is followed: a page
    listing twenty PDFs is a listing page, and its links are already in the
    frontier.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag, attribute in (("iframe", "src"), ("embed", "src"), ("object", "data")):
        for element in soup.find_all(tag):
            raw = element.get(attribute)
            if not raw:
                continue
            try:
                candidate = normalize_url(str(raw), base=page_url)
            except Exception:  # noqa: BLE001
                continue
            if looks_like_document_url(candidate):
                return candidate
    return None


@dataclass(order=True)
class _Frontier:
    """One queued URL. Ordered so heapq pops the most useful page next.

    priority first, then depth, then insertion order - so a shallow admissions
    page beats a deep one, and two equally good pages are fetched in the order
    they were found rather than alphabetically by URL.
    """

    priority: int
    depth: int
    sequence: int
    url: str = field(compare=False)
    discovered_from: str | None = field(default=None, compare=False)


async def crawl_site(  # noqa: PLR0915 - one long, linear, heavily-annotated loop
    scope: CrawlScope,
    max_pages: int,
    *,
    settings: Settings | None = None,
    is_cancelled: Any = None,
    on_page: Any = None,
    on_batch: BatchHook | None = None,
    on_stage: StageHook | None = None,
) -> CrawlOutcome:
    """Discovers and fetches up to `max_pages` pages.

    `is_cancelled` is an async callable checked between pages. `on_page` is called
    with each PageRecord so the ledger can be written as the crawl runs.
    `on_batch` is called with each group of fetched pages so the caller can index
    them WHILE the crawl continues - the difference between a cancelled crawl that
    kept 40 pages and one that kept none. `on_stage` reports coarse progress.
    """
    config = settings or get_settings()
    started = time.monotonic()

    pages: list[PageRecord] = []
    linked_documents: list[str] = []
    seen: set[str] = set()
    fetched_http = 0
    fetched_browser = 0
    cancelled = False
    over_limit = 0
    start_url_unreachable = False
    counter = itertools.count()
    batch: list[PageRecord] = []
    batch_size = max(1, config.crawl_build_batch_size)

    async def stage(name: str, **counters: Any) -> None:
        if on_stage is not None:
            await on_stage(name, **counters)

    async def record(page: PageRecord) -> None:
        pages.append(page)
        if on_page is not None:
            await on_page(page)

    async def flush(force: bool = False) -> None:
        """Hands the accumulated pages to the builder."""
        nonlocal batch
        if not batch or on_batch is None:
            return
        if not force and len(batch) < batch_size:
            return
        ready, batch = batch, []
        await stage(
            STAGE_PROCESSING,
            pages_found=len(seen),
            pages_read=fetched_http + fetched_browser,
        )
        await on_batch(ready)
        await stage(
            STAGE_READING_PAGES,
            pages_found=len(seen),
            pages_read=fetched_http + fetched_browser,
        )

    def note_document(url: str) -> None:
        if url not in linked_documents and len(linked_documents) < config.crawler_max_linked_files:
            linked_documents.append(url)

    client = build_client(config)
    browser = BrowserSession(config)
    # Every DNS answer, success or permanent failure, is remembered for this
    # crawl only - including inside Chromium's route handler, which screens every
    # sub-request and would otherwise re-resolve the same CDN on every page.
    with dns_cache_scope():
        try:
            await stage(STAGE_CHECKING_ROBOTS)
            robots: RobotsPolicy = await load_robots(client, scope.start_url, config)
            limiter = _DomainLimiter(config.crawler_per_domain_concurrency, robots.crawl_delay)

            # --- discovery -------------------------------------------------
            await stage(STAGE_READING_SITEMAP)
            sitemap_entries = await discover_sitemap_entries(
                client, scope.start_url, robots.sitemap_urls, config
            )
            lastmod_by_url = {entry.url: entry.lastmod for entry in sitemap_entries}

            await stage(STAGE_DISCOVERING)
            frontier: list[_Frontier] = []

            def push(url: str, depth: int, from_url: str | None, anchor: str = "") -> None:
                heapq.heappush(
                    frontier,
                    _Frontier(
                        priority=url_priority(url, anchor),
                        depth=depth,
                        sequence=next(counter),
                        url=url,
                        discovered_from=from_url,
                    ),
                )

            if sitemap_entries:
                logger.info("crawl_using_sitemap", entries=len(sitemap_entries))
                for entry in sitemap_entries:
                    if scope.is_same_site(entry.url):
                        push(entry.url, 0, "sitemap")
            else:
                logger.info("crawl_using_bfs")
            # The start URL is always worth having and always goes first: a home
            # page rarely contains any of the priority words, and it is the one
            # page guaranteed to link to the rest of the site.
            if scope.start_url not in {item.url for item in frontier}:
                heapq.heappush(
                    frontier,
                    _Frontier(PRIORITY_CRITICAL, -1, next(counter), scope.start_url, None),
                )

            discovered = len(frontier)
            indexable = 0
            await stage(STAGE_READING_PAGES, pages_found=discovered, pages_read=0)

            while frontier and indexable < max_pages:
                if is_cancelled is not None and await is_cancelled():
                    cancelled = True
                    logger.info("crawl_cancelled", fetched=fetched_http + fetched_browser)
                    break

                item = heapq.heappop(frontier)
                url, depth, from_url = item.url, max(item.depth, 0), item.discovered_from
                url = normalize_url(url)
                if url in seen:
                    continue
                seen.add(url)

                if not scope.is_same_site(url):
                    continue

                reason = scope.filter_reason(url) or scope.note_query_variant(url)
                if reason == "is_document":
                    # A document found in the sitemap or written straight into the
                    # start URL: the file pipeline handles it, the browser never
                    # sees it.
                    note_document(url)
                    await record(
                        PageRecord(
                            url=url,
                            depth=depth,
                            status="skipped",
                            reason="is_document",
                            discovered_from=from_url,
                        )
                    )
                    continue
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
                fetch_started = time.monotonic()
                try:
                    async with limiter:
                        result = await _fetch_with_retries(client, url, scope, config)
                except UnsafeUrl as exc:
                    if url == scope.start_url:
                        start_url_unreachable = True
                    await record(
                        PageRecord(
                            url=url,
                            depth=depth,
                            status="blocked",
                            reason=exc.reason,
                            discovered_from=from_url,
                            fetch_ms=int((time.monotonic() - fetch_started) * 1000),
                        )
                    )
                    continue
                except FetchError as exc:
                    if url == scope.start_url and exc.reason in TRANSIENT_FETCH_REASONS:
                        start_url_unreachable = True
                    await record(
                        PageRecord(
                            url=url,
                            depth=depth,
                            status="blocked" if exc.reason == "offsite_redirect" else "failed",
                            reason=exc.reason,
                            discovered_from=from_url,
                            fetch_ms=int((time.monotonic() - fetch_started) * 1000),
                        )
                    )
                    continue
                fetch_ms = int((time.monotonic() - fetch_started) * 1000)

                # --- is this a file rather than a page? -------------------
                # Checked on the RESPONSE as well as the URL, because a viewer
                # with no filename in it (`download.php?id=4821`) gives nothing
                # away until it answers. Either way it goes to the file pipeline
                # and never to Chromium, which is what used to burn a full
                # browser timeout on every one of pict.edu's PDFs.
                if document_content_type(
                    result.headers.get("content-type"),
                    result.headers.get("content-disposition"),
                ):
                    note_document(url)
                    await record(
                        PageRecord(
                            url=url,
                            depth=depth,
                            status="skipped",
                            reason="is_document",
                            http_status=result.status_code,
                            discovered_from=from_url,
                            fetch_ms=fetch_ms,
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
                            fetch_ms=fetch_ms,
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
                            fetch_ms=fetch_ms,
                        )
                    )
                    continue

                if result.status_code in (404, 410):
                    await record(
                        PageRecord(
                            url=url,
                            depth=depth,
                            status="failed",
                            reason="http_404",
                            http_status=result.status_code,
                            discovered_from=from_url,
                            fetch_ms=fetch_ms,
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
                            fetch_ms=fetch_ms,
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
                            fetch_ms=fetch_ms,
                        )
                    )
                    continue

                content_type = (result.content_type or "").lower()
                if content_type and not content_type.startswith(
                    ("text/html", "application/xhtml+xml", "text/plain")
                ):
                    await record(
                        PageRecord(
                            url=url,
                            depth=depth,
                            status="skipped",
                            reason="not_html",
                            http_status=result.status_code,
                            discovered_from=from_url,
                            fetch_ms=fetch_ms,
                        )
                    )
                    continue

                extract_started = time.monotonic()
                html = result.content.decode("utf-8", errors="replace")
                document = extract_html(html, url)
                extract_ms = int((time.monotonic() - extract_started) * 1000)
                fetch_method = "http"
                browser_ms = 0
                fetched_http += 1

                # A viewer page that returned HTML wrapping a PDF: take the PDF
                # and stop - there is no point rendering the wrapper.
                embedded = (
                    _embedded_document_url(html, url)
                    if word_count(document.blocks) < config.crawler_browser_word_threshold
                    else None
                )
                if embedded is not None and scope.is_same_site(embedded):
                    note_document(embedded)
                    fetched_http -= 1
                    await record(
                        PageRecord(
                            url=url,
                            depth=depth,
                            status="skipped",
                            reason="is_document",
                            http_status=result.status_code,
                            discovered_from=from_url,
                            fetch_ms=fetch_ms,
                            extract_ms=extract_ms,
                        )
                    )
                    continue

                # --- browser fallback -----------------------------------
                if browser.enabled and looks_like_empty_shell(
                    html, document.blocks, config.crawler_browser_word_threshold
                ):
                    try:
                        rendered = await browser.fetch(url)
                        browser_ms = rendered.duration_ms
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
                    # A canonical pointing off-site is a mistake or a hijack
                    # attempt; keep our own URL in that case.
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
                    fetch_ms=fetch_ms,
                    browser_ms=browser_ms,
                    extract_ms=extract_ms,
                    contact_lines=extract_contact_lines(html),
                )
                await record(page)
                batch.append(page)
                indexable += 1
                await flush()

                # --- new links -------------------------------------------
                queued = {entry.url for entry in frontier}
                for link, anchor in _extract_links(html, url):
                    if link in seen or link in queued:
                        continue
                    if not scope.is_same_site(link):
                        continue
                    if scope.is_document_link(link):
                        # A linked PDF is taken at any depth: the document IS the
                        # answer on a college site, and the depth limit exists to
                        # bound link-following, not to ration files.
                        note_document(link)
                        # Recorded in the ledger too. Without a row the Pages
                        # drawer cannot say "this PDF was read as a document" and
                        # the owner looking for their fee structure sees nothing
                        # at all about the URL they know it lives at.
                        seen.add(link)
                        await record(
                            PageRecord(
                                url=link,
                                depth=depth + 1,
                                status="skipped",
                                reason="is_document",
                                discovered_from=url,
                            )
                        )
                        continue
                    if depth >= config.crawler_max_depth:
                        # Recorded rather than dropped silently. "Why isn't this
                        # page in my chatbot?" had no answer before, and the
                        # honest one - "it is six clicks from your home page" -
                        # comes with an action: paste the link.
                        seen.add(link)
                        await record(
                            PageRecord(
                                url=link,
                                depth=depth + 1,
                                status="skipped",
                                reason="depth_limit",
                                discovered_from=url,
                            )
                        )
                        continue
                    push(link, depth + 1, url, anchor)
                    queued.add(link)
                    discovered += 1

            # Anything still queued was found, was in scope, and lost to the cap.
            # Recorded as rows so "Read more pages" starts from here.
            if frontier:
                await stage(STAGE_FINISHING)
                for leftover in frontier:
                    if leftover.url in seen:
                        continue
                    over_limit += 1
                    await record(
                        PageRecord(
                            url=leftover.url,
                            depth=max(leftover.depth, 0),
                            status="skipped",
                            reason="page_limit",
                            discovered_from=leftover.discovered_from,
                        )
                    )

            await flush(force=True)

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
                over_limit=over_limit,
                start_url_unreachable=start_url_unreachable,
                browser_disabled_reason=browser.disabled_reason,
            )
        finally:
            await client.aclose()
            await browser.aclose()


def host_for(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()
