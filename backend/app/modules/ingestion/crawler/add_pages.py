"""Adding named URLs to a website source, without crawling anything.

The escape hatch for every reason a crawl can legitimately miss a page: it was
six clicks deep, it was over the page limit, it was reachable only from a
JavaScript menu, or the owner simply knows where their fee structure lives and we
do not. "Missing an important page, like your fee structure? Paste its link here."

It is NOT a second crawler. No links are followed, no depth applies, and no
frontier is built - exactly the URLs given are fetched. What it does keep is every
rule that makes crawling safe and polite, because the URL still comes from the
internet and is still fetched by our server:

  * same site - a website source covers one registrable domain, and an owner who
    can point it at any URL can point it at a competitor's site or at a page that
    does not belong to them.
  * the full SSRF validation, through safe_fetch, identically to a crawl.
  * robots.txt - we ask the site's own rules even for a page the owner named. The
    owner of the chatbot is not always the owner of the website, and a disallowed
    path is disallowed.

Depth is the ONE crawl rule deliberately not applied: "it is too deep" is the
reason the owner is here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import structlog

from app.core.config import Settings, get_settings
from app.core.tenancy import SessionFactory
from app.modules.ingestion.crawler.build import IncrementalBuilder
from app.modules.ingestion.crawler.crawl import PageRecord, _hash_blocks
from app.modules.ingestion.crawler.html_extract import extract_html, word_count
from app.modules.ingestion.crawler.robots import load_robots
from app.modules.ingestion.crawler.safe_fetch import (
    FetchError,
    UnsafeUrl,
    build_client,
    dns_cache_scope,
    fetch,
)
from app.modules.ingestion.crawler.urls import (
    CrawlScope,
    document_content_type,
    looks_like_document_url,
    normalize_url,
)
from app.modules.ingestion.embedding import Embedder

logger = structlog.get_logger(__name__)

MAX_URLS_PER_REQUEST = 20


@dataclass
class AddPagesOutcome:
    pages: list[PageRecord] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    elapsed_ms: int = 0

    @property
    def indexed(self) -> int:
        return sum(1 for page in self.pages if page.status == "indexed")


async def add_pages(
    session_factory: SessionFactory,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    source_id: UUID,
    start_url: str,
    urls: list[str],
    embedder: Embedder,
    settings: Settings | None = None,
    include_subdomains: bool = False,
) -> AddPagesOutcome:
    """Fetches and indexes exactly `urls`. Documents go to the file pipeline."""
    config = settings or get_settings()
    started = time.monotonic()
    scope = CrawlScope(start_url=start_url, include_subdomains=include_subdomains)
    outcome = AddPagesOutcome()

    builder = IncrementalBuilder(
        session_factory,
        tenant_id=tenant_id,
        kb_id=kb_id,
        source_id=source_id,
        embedder=embedder,
        # No start_url: the site-wide information document belongs to a crawl,
        # which has the statistics to build it. Adding one page says nothing
        # about what the site repeats.
        start_url=None,
        settings=config,
    )
    await builder.prepare()

    client = build_client(config)
    with dns_cache_scope():
        try:
            robots = await load_robots(client, scope.start_url, config)

            for raw_url in urls[:MAX_URLS_PER_REQUEST]:
                try:
                    url = normalize_url(raw_url)
                except Exception:  # noqa: BLE001 - an unparseable URL is the owner's typo
                    outcome.pages.append(
                        PageRecord(url=raw_url, depth=0, status="failed", reason="bad_url")
                    )
                    continue

                if not scope.is_same_site(url):
                    outcome.pages.append(
                        PageRecord(url=url, depth=0, status="blocked", reason="different_website")
                    )
                    continue

                if not robots.can_fetch(url):
                    outcome.pages.append(
                        PageRecord(url=url, depth=0, status="blocked", reason="robots_disallowed")
                    )
                    continue

                if looks_like_document_url(url):
                    outcome.documents.append(url)
                    outcome.pages.append(
                        PageRecord(url=url, depth=0, status="skipped", reason="is_document")
                    )
                    continue

                page = await _fetch_one(client, url, scope, config)
                outcome.pages.append(page)
                if page.status == "skipped" and page.reason == "is_document":
                    outcome.documents.append(page.canonical_url or page.url)

            # Indexed as one batch. The builder's boilerplate fingerprint stays
            # empty - one page cannot tell us what the site repeats, and guessing
            # from one page would strip its real content.
            fetched = [page for page in outcome.pages if page.status == "fetched"]
            if fetched:
                await builder.add_batch(fetched)
                await builder.finalise()
        finally:
            await client.aclose()

    outcome.elapsed_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "pages_added",
        source_id=str(source_id),
        requested=len(urls),
        indexed=outcome.indexed,
        documents=len(outcome.documents),
    )
    return outcome


async def _fetch_one(client: Any, url: str, scope: CrawlScope, config: Settings) -> PageRecord:
    """One URL, with the same safety rules and the same verdicts as a crawl."""
    fetch_started = time.monotonic()
    try:
        result = await fetch(
            client,
            url,
            settings=config,
            allowed_content_types=None,
            same_site_check=scope.is_same_site,
            allow_private_host=True,
        )
    except UnsafeUrl as exc:
        return PageRecord(url=url, depth=0, status="blocked", reason=exc.reason)
    except FetchError as exc:
        return PageRecord(
            url=url,
            depth=0,
            status="blocked" if exc.reason == "offsite_redirect" else "failed",
            reason=exc.reason,
        )
    fetch_ms = int((time.monotonic() - fetch_started) * 1000)

    if document_content_type(
        result.headers.get("content-type"), result.headers.get("content-disposition")
    ):
        return PageRecord(
            url=url,
            depth=0,
            status="skipped",
            reason="is_document",
            canonical_url=url,
            fetch_ms=fetch_ms,
        )

    if result.status_code != 200:
        return PageRecord(
            url=url,
            depth=0,
            status="failed",
            reason=f"http_{result.status_code}",
            http_status=result.status_code,
            fetch_ms=fetch_ms,
        )

    extract_started = time.monotonic()
    html = result.content.decode("utf-8", errors="replace")
    document = extract_html(html, url)
    extract_ms = int((time.monotonic() - extract_started) * 1000)

    canonical = str(document.metadata.get("canonical") or "") or None
    if canonical:
        canonical = normalize_url(canonical, base=url)
        if not scope.is_same_site(canonical):
            canonical = None

    return PageRecord(
        url=url,
        depth=0,
        status="fetched",
        http_status=result.status_code,
        fetch_method="http",
        canonical_url=canonical or url,
        content_hash=_hash_blocks(document.blocks),
        etag=result.etag,
        last_modified=result.last_modified,
        title=document.title,
        blocks=document.blocks,
        word_count=word_count(document.blocks),
        fetch_ms=fetch_ms,
        extract_ms=extract_ms,
    )
