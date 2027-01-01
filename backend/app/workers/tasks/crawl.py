"""The website crawl task, on its own Celery queue.

A crawl can take minutes: forty pages at one request every half-second, plus a
browser render or two. On the default queue that would sit in front of every file
upload from every other tenant, so crawls run on the "crawl" queue with its own
worker (see the worker-crawl service). Uploads stay responsive no matter how long
a crawl runs.

The job ends as one of four states, and the distinction is what the customer
sees:
  succeeded - everything we were allowed to fetch was indexed
  partial   - some pages failed or were blocked, but we indexed something
  cancelled - the owner stopped it; whatever was already indexed is kept
  failed    - nothing was indexed; the message explains why in their words

`cancelled` is new, and it matters because pages are now indexed incrementally.
Cancel used to be recorded as `failed`, which was defensible when cancelling
really did throw away every page; once a cancelled crawl keeps the forty pages it
had already added, calling that a failure tells the owner to start again when
what they want is "read more pages".

PROGRESS IS WRITTEN, NOT DERIVED. The worker updates ingestion_jobs.stage and
three counters as it moves. The first minute of a crawl without a sitemap is
robots.txt, a sitemap probe and link discovery - real work that moves no counter
- and a card showing Found/Read/Added = 0 for a minute reads as "stuck" to the
only person who can tell the difference.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.observability.chat import build_job_trace, finalise
from app.core.tenancy import run_async_blocking, task_engine_session, tenant_session
from app.modules.ingestion.crawler.add_pages import add_pages
from app.modules.ingestion.crawler.build import IncrementalBuilder
from app.modules.ingestion.crawler.coverage import coverage_summary
from app.modules.ingestion.crawler.crawl import (
    STAGE_DONE,
    STAGE_FINISHING,
    STAGE_QUEUED,
    STAGE_READING_PAGES,
    PageRecord,
    crawl_site,
)
from app.modules.ingestion.crawler.urls import CrawlScope
from app.modules.ingestion.models import CrawlPage, Document, IngestionJob, Source
from app.modules.ingestion.pipeline import resolve_embedder
from app.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)


# Fallback when neither the source nor the plan says otherwise. Read from config
# so the worker and the Add-website form cannot drift apart.
def _default_max_pages() -> int:
    return get_settings().crawl_default_max_pages


FRIENDLY_FAILURES = {
    "cloudflare_challenge": (
        "This website blocks automated access, so we could not read it. "
        "Please upload your brochure PDFs instead."
    ),
    "robots_disallowed": (
        "This website's robots.txt asks crawlers not to read it, and we respect "
        "that. Please upload your brochure PDFs instead."
    ),
    "timeout": (
        "This website did not respond in time. Please check the address and try "
        "again, or upload your brochure PDFs instead."
    ),
    "http_404": "We could not find that page. Please check the web address.",
    "dns_nxdomain": ("We couldn't reach your website. Please check the address and try again."),
    "dns_unavailable": ("We couldn't reach your website. Please check the address and try again."),
}

UNREACHABLE_MESSAGE = "We couldn't reach your website. Please check the address and try again."


def _string_list(value: object) -> list[str]:
    """jsonb gives back `object`; a malformed pattern list must not kill a crawl."""
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _page_to_row(page: PageRecord, tenant_id: UUID, job_id: UUID, source_id: UUID) -> CrawlPage:
    return CrawlPage(
        tenant_id=tenant_id,
        job_id=job_id,
        source_id=source_id,
        url=page.url,
        canonical_url=page.canonical_url,
        depth=page.depth,
        discovered_from=page.discovered_from,
        status=page.status,
        reason=page.reason,
        http_status=page.http_status,
        fetch_method=page.fetch_method,
        content_hash=page.content_hash,
        etag=page.etag,
        last_modified=page.last_modified,
        sitemap_lastmod=page.sitemap_lastmod,
        document_id=page.document_id,
        # The extracted blocks used to be persisted here so a second phase could
        # read them back. There is no second phase any more - the builder holds
        # the batch it is working on in memory and commits it before the crawl
        # moves on - so this is one less jsonb write per page.
        blocks=None,
        word_count=page.word_count,
        fetch_ms=page.fetch_ms or None,
        browser_ms=page.browser_ms or None,
        extract_ms=page.extract_ms or None,
    )


async def _run_crawl(tenant_id: UUID, source_id: UUID, job_id: UUID) -> dict[str, Any]:
    config = get_settings()
    log = logger.bind(tenant_id=str(tenant_id), source_id=str(source_id), job_id=str(job_id))
    trace = build_job_trace(kind="crawl", tenant_id=tenant_id, job_id=job_id, source_id=source_id)

    async with task_engine_session() as factory:

        async def cancelled() -> bool:
            async with tenant_session(tenant_id, session_factory=factory) as session:
                flag = await session.scalar(
                    select(IngestionJob.cancel_requested).where(IngestionJob.id == job_id)
                )
            return bool(flag)

        async def set_job(**values: Any) -> None:
            async with tenant_session(tenant_id, session_factory=factory) as session:
                await session.execute(
                    update(IngestionJob).where(IngestionJob.id == job_id).values(**values)
                )

        # --- claim the job and read the configuration ------------------
        async with tenant_session(tenant_id, session_factory=factory) as session:
            source = await session.scalar(select(Source).where(Source.id == source_id))
            if source is None:
                raise RuntimeError("source disappeared before the crawl started")
            crawl_config = dict(source.crawl_config or {})
            kb_id = source.kb_id
            plan_max_pages = await _plan_max_pages(session)

        start_url = str(crawl_config.get("start_url") or source.url or "")
        raw_max_pages = crawl_config.get("max_pages")
        requested = int(raw_max_pages) if isinstance(raw_max_pages, int) else _default_max_pages()
        # The hard cap is the SMALLER of what the customer asked for and what their
        # plan allows - never the larger.
        max_pages = max(1, min(requested, plan_max_pages or requested))

        await set_job(
            status="running",
            started_at=datetime.now(UTC),
            stage=STAGE_QUEUED,
            pages_found=0,
            pages_read=0,
            pages_added=0,
            pages_target=max_pages,
        )

        scope = CrawlScope(
            start_url=start_url,
            include_subdomains=bool(crawl_config.get("include_subdomains", False)),
            include_patterns=_string_list(crawl_config.get("include_patterns")),
            exclude_patterns=_string_list(crawl_config.get("exclude_patterns")),
        )

        log.info("crawl_started", start_url=start_url, max_pages=max_pages)

        # ONE trace for the whole crawl, with a span per stage and one per BATCH -
        # never one per page. A 200-page crawl is one unit of work a human cares
        # about; per-page spans would multiply the billable units by 200 and bury
        # the question anyone actually asks. The per-page detail is in
        # crawl_pages, which is queryable and free.
        trace.metadata.update({"start_url": start_url, "max_pages": max_pages, "kb_id": str(kb_id)})

        embedder = resolve_embedder()
        builder = IncrementalBuilder(
            factory,
            tenant_id=tenant_id,
            kb_id=kb_id,
            source_id=source_id,
            embedder=embedder,
            start_url=scope.start_url,
            is_cancelled=cancelled,
            settings=config,
        )

        pages_read = 0
        batch_number = 0

        async def on_stage(name: str, **counters: Any) -> None:
            await set_job(stage=name, **{k: v for k, v in counters.items() if v is not None})

        async def on_page(page: PageRecord) -> None:
            """Writes the ledger row as the page is decided, not at the end.

            One small insert per URL. The drawer is then live, and a worker that
            dies mid-crawl leaves a ledger explaining how far it got instead of
            nothing at all.
            """
            nonlocal pages_read
            if page.status == "fetched":
                pages_read += 1
            async with tenant_session(tenant_id, session_factory=factory) as session:
                session.add(_page_to_row(page, tenant_id, job_id, source_id))

        async def on_batch(batch: list[PageRecord]) -> None:
            """Indexes one batch and updates both the ledger and the counters."""
            nonlocal batch_number
            batch_number += 1
            with trace.observe(f"build.batch.{batch_number}") as step:
                await builder.add_batch(batch)
                step.set(
                    pages=len(batch),
                    documents_indexed=builder.stats.documents_indexed,
                    chunks=builder.stats.chunks,
                )
            await _update_ledger(factory, tenant_id, job_id, batch)
            await set_job(
                pages_added=builder.stats.documents_indexed + builder.stats.documents_unchanged,
                pages_read=pages_read,
            )

        # --- crawl and build, interleaved ---------------------------------
        with trace.observe("crawl") as step:
            outcome = await crawl_site(
                scope,
                max_pages,
                settings=config,
                is_cancelled=cancelled,
                on_page=on_page,
                on_batch=on_batch,
                on_stage=on_stage,
            )
            step.set(
                pages_seen=len(outcome.pages),
                fetched=sum(1 for p in outcome.pages if p.status in {"fetched", "indexed"}),
                failed=sum(1 for p in outcome.pages if p.status == "failed"),
                skipped=sum(1 for p in outcome.pages if p.status == "skipped"),
                over_limit=outcome.over_limit,
                # One metadata key, not **expanded: Observation.set has named
                # parameters of its own (model, usage, cost_inr), and expanding a
                # dict of measurements into it collides with them.
                timings=outcome.timing_percentiles(),
            )

        with trace.observe("finalise") as step:
            await on_stage(STAGE_FINISHING)
            build_stats = await builder.finalise()
            step.set(
                documents_indexed=build_stats.documents_indexed,
                documents_unchanged=build_stats.documents_unchanged,
                duplicates=build_stats.duplicates,
                chunks=build_stats.chunks,
                embedded_tokens=build_stats.embedded_tokens,
                boilerplate_blocks_removed=build_stats.boilerplate_blocks_removed,
                rebuilt_after_final_pass=build_stats.rebuilt_after_final_pass,
                site_info_blocks=build_stats.site_info_blocks,
                build_ms=build_stats.build_ms,
                embed_ms=build_stats.embed_ms,
                model=embedder.model_name,
            )

        # The final pass can change a page's verdict, so the ledger is brought up
        # to date once more at the end.
        await _update_ledger(factory, tenant_id, job_id, outcome.pages)

        # --- linked documents through the existing file pipeline -------------
        linked = 0
        if outcome.linked_documents and not outcome.cancelled:
            linked = await _queue_linked_documents(
                factory, tenant_id, kb_id, source_id, outcome.linked_documents
            )

        skipped_by_reason = outcome.counts_by("skipped")
        failed_by_reason = {**outcome.counts_by("failed"), **outcome.counts_by("blocked")}
        duplicate_by_reason = outcome.counts_by("duplicate")
        build_stats.skipped_by_reason = skipped_by_reason

        stats: dict[str, Any] = {
            "discovered": outcome.discovered,
            "fetched_http": outcome.fetched_http,
            "fetched_browser": outcome.fetched_browser,
            "skipped_by_reason": skipped_by_reason,
            "duplicates": build_stats.duplicates,
            "failed_by_reason": failed_by_reason,
            "documents_indexed": build_stats.documents_indexed,
            "documents_unchanged": build_stats.documents_unchanged,
            "linked_files_queued": linked,
            "linked_files_found": len(outcome.linked_documents),
            "chunks": build_stats.chunks,
            "embedded_tokens": build_stats.embedded_tokens,
            "boilerplate_blocks_removed": build_stats.boilerplate_blocks_removed,
            "rebuilt_after_final_pass": build_stats.rebuilt_after_final_pass,
            "site_info_blocks": build_stats.site_info_blocks,
            "over_limit": outcome.over_limit,
            "crawl_ms": outcome.crawl_ms,
            "build_ms": build_stats.build_ms,
            "embed_ms": build_stats.embed_ms,
            "timings": outcome.timing_percentiles(),
            # One consistent vocabulary, computed once, used by the card, the
            # drawer and the API. See crawler/coverage.py.
            "coverage": coverage_summary(
                {**skipped_by_reason, **failed_by_reason, **duplicate_by_reason}
            ),
        }
        if outcome.browser_disabled_reason:
            stats["browser_disabled"] = outcome.browser_disabled_reason

        status, error = _final_status(outcome, build_stats, stats)

        await set_job(
            status=status,
            finished_at=datetime.now(UTC),
            stats=stats,
            error=error,
            stage=STAGE_DONE,
            pages_found=len(outcome.pages),
            pages_read=pages_read,
            pages_added=build_stats.documents_indexed + build_stats.documents_unchanged,
        )
        async with tenant_session(tenant_id, session_factory=factory) as session:
            await session.execute(
                update(Source)
                .where(Source.id == source_id)
                .values(
                    status="ready" if status != "failed" else "failed",
                    last_synced_at=datetime.now(UTC),
                )
            )

        # A knowledge base whose corpus just changed needs its thresholds
        # re-measured against it. Debounced to once an hour inside the task, so
        # nine sources finishing together cost one calibration.
        if status != "failed" and config.calibration_auto_enabled:
            from app.workers.tasks.calibration import recalibrate

            recalibrate.delay(str(tenant_id), str(kb_id))

        log.info(
            "crawl_finished",
            status=status,
            **{k: v for k, v in stats.items() if isinstance(v, int)},
        )
        trace.metadata.update(
            {"status": status, **{k: v for k, v in stats.items() if isinstance(v, int)}}
        )
        if status == "failed" and trace.observations:
            trace.observations[-1].fail(error or "crawl_failed")
        finalise(trace)
        return {"status": status, **stats}


async def _update_ledger(
    factory: Any, tenant_id: UUID, job_id: UUID, pages: list[PageRecord]
) -> None:
    """Writes back what the build decided about each page."""
    if not pages:
        return
    async with tenant_session(tenant_id, session_factory=factory) as session:
        for page in pages:
            await session.execute(
                update(CrawlPage)
                .where(CrawlPage.job_id == job_id, CrawlPage.url == page.url)
                .values(
                    status=page.status,
                    reason=page.reason,
                    document_id=page.document_id,
                    word_count=page.word_count,
                )
            )


def _final_status(outcome: Any, build_stats: Any, stats: dict[str, Any]) -> tuple[str, str | None]:
    """succeeded / partial / cancelled / failed, plus a message for the customer."""
    indexed = build_stats.documents_indexed + build_stats.documents_unchanged

    if outcome.cancelled:
        # Cancelled is its own status now that pages are indexed as they are
        # fetched: the owner stopped a crawl that had already added real pages,
        # and those pages are still there.
        return "cancelled", (
            f"cancelled: You stopped this crawl. The {indexed} pages it had already "
            "added are still in your chatbot."
        )

    if outcome.start_url_unreachable and indexed == 0:
        # The address itself did not answer. Everything downstream of that is
        # noise, so it gets its own message rather than "we could not read any
        # pages", which sounds like the site's fault.
        return "failed", f"unreachable: {UNREACHABLE_MESSAGE}"

    failures = stats["failed_by_reason"]
    if indexed == 0:
        # Pick the most common reason and explain it in the customer's words.
        reason = max(failures, key=lambda key: failures[key]) if failures else None
        skipped = stats["skipped_by_reason"]
        if reason is None and skipped:
            reason = max(skipped, key=lambda key: skipped[key])
        message = FRIENDLY_FAILURES.get(
            reason or "",
            "We could not read any pages from this website. Please check the "
            "address, or upload your brochure PDFs instead.",
        )
        return "failed", f"{reason or 'no_pages_indexed'}: {message}"

    if failures or stats["skipped_by_reason"]:
        return "partial", None
    return "succeeded", None


async def _plan_max_pages(session: AsyncSession) -> int | None:
    from app.modules.billing.models import Plan, Subscription

    limits = await session.scalar(
        select(Plan.limits).join(Subscription, Subscription.plan_id == Plan.id).limit(1)
    )
    if not isinstance(limits, dict):
        return None
    value = limits.get("max_pages")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


async def _queue_linked_documents(
    factory: Any, tenant_id: UUID, kb_id: UUID, source_id: UUID, urls: list[str]
) -> int:
    """Downloads linked PDFs/DOCX and hands them to the EXISTING file pipeline.

    Deliberately reuses process_document rather than re-implementing extraction:
    a PDF linked from a website is the same thing as a PDF someone uploaded.
    """
    from app.modules.ingestion.crawler.linked_files import download_linked_document

    queued = 0
    for url in urls:
        try:
            async with tenant_session(tenant_id, session_factory=factory) as session:
                if await download_linked_document(
                    session,
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    source_id=source_id,
                    url=url,
                ):
                    queued += 1
        except Exception as exc:  # noqa: BLE001 - one bad PDF must not fail the crawl
            logger.warning("linked_document_failed", url=url, error=str(exc))
    return queued


@celery_app.task(name="crawl.crawl_website", queue="crawl")  # type: ignore[misc]
def crawl_website(tenant_id: str, source_id: str, job_id: str) -> dict[str, Any]:
    """Crawls one website source end to end."""
    tenant = UUID(tenant_id)
    source = UUID(source_id)
    job = UUID(job_id)

    try:
        return run_async_blocking(lambda: _run_crawl(tenant, source, job))
    except Exception:  # noqa: BLE001 - the job must never be left "running"
        logger.exception(
            "crawl_unexpected_error",
            tenant_id=tenant_id,
            source_id=source_id,
            job_id=job_id,
        )
        run_async_blocking(lambda: _fail_job(tenant, job))
        return {"status": "failed", "error_code": "internal_error"}


async def _fail_job(tenant_id: UUID, job_id: UUID) -> None:
    async with (
        task_engine_session() as factory,
        tenant_session(tenant_id, session_factory=factory) as session,
    ):
        await session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(
                status="failed",
                finished_at=datetime.now(UTC),
                error=(
                    "internal_error: Something went wrong while reading this website. "
                    "Please try again, or contact support if it keeps happening."
                ),
            )
        )


async def _run_add_pages(
    tenant_id: UUID, source_id: UUID, job_id: UUID, urls: list[str]
) -> dict[str, Any]:
    """Fetches and indexes exactly the URLs the owner named."""
    config = get_settings()
    trace = build_job_trace(
        kind="add_pages", tenant_id=tenant_id, job_id=job_id, source_id=source_id
    )

    async with task_engine_session() as factory:
        async with tenant_session(tenant_id, session_factory=factory) as session:
            source = await session.scalar(select(Source).where(Source.id == source_id))
            if source is None:
                raise RuntimeError("source disappeared before the pages were added")
            crawl_config = dict(source.crawl_config or {})
            kb_id = source.kb_id
            await session.execute(
                update(IngestionJob)
                .where(IngestionJob.id == job_id)
                .values(
                    status="running",
                    started_at=datetime.now(UTC),
                    stage=STAGE_READING_PAGES,
                    pages_target=len(urls),
                )
            )

        start_url = str(crawl_config.get("start_url") or source.url or "")

        with trace.observe("add_pages") as step:
            outcome = await add_pages(
                factory,
                tenant_id=tenant_id,
                kb_id=kb_id,
                source_id=source_id,
                start_url=start_url,
                urls=urls,
                embedder=resolve_embedder(),
                settings=config,
                include_subdomains=bool(crawl_config.get("include_subdomains", False)),
            )
            step.set(requested=len(urls), indexed=outcome.indexed)

        # The ledger rows belong to THIS job, so the drawer shows what happened to
        # each URL the owner pasted.
        async with tenant_session(tenant_id, session_factory=factory) as session:
            session.add_all(
                [_page_to_row(page, tenant_id, job_id, source_id) for page in outcome.pages]
            )

        linked = 0
        if outcome.documents:
            linked = await _queue_linked_documents(
                factory, tenant_id, kb_id, source_id, outcome.documents
            )

        reasons = Counter(
            page.reason or "unknown" for page in outcome.pages if page.status != "indexed"
        )
        stats: dict[str, Any] = {
            "requested": len(urls),
            "documents_indexed": outcome.indexed,
            "linked_files_queued": linked,
            "failed_by_reason": dict(reasons),
            "coverage": coverage_summary(dict(reasons)),
            "elapsed_ms": outcome.elapsed_ms,
        }
        status_value = "succeeded" if outcome.indexed or linked else "failed"
        error = (
            None
            if status_value == "succeeded"
            else "no_pages_added: We could not read any of those pages. Check the links "
            "and that they are on your own website."
        )

        async with tenant_session(tenant_id, session_factory=factory) as session:
            await session.execute(
                update(IngestionJob)
                .where(IngestionJob.id == job_id)
                .values(
                    status=status_value,
                    finished_at=datetime.now(UTC),
                    stats=stats,
                    error=error,
                    stage=STAGE_DONE,
                    pages_found=len(outcome.pages),
                    pages_read=len(outcome.pages),
                    pages_added=outcome.indexed,
                )
            )

        trace.metadata.update({"status": status_value, "indexed": outcome.indexed})
        finalise(trace)
        return {"status": status_value, **stats}


@celery_app.task(name="crawl.add_source_pages", queue="crawl")  # type: ignore[misc]
def add_source_pages(
    tenant_id: str, source_id: str, job_id: str, urls: list[str]
) -> dict[str, Any]:
    """Adds named URLs to an existing website source."""
    tenant = UUID(tenant_id)
    source = UUID(source_id)
    job = UUID(job_id)
    try:
        return run_async_blocking(lambda: _run_add_pages(tenant, source, job, urls))
    except Exception:  # noqa: BLE001 - the job must never be left "running"
        logger.exception("add_pages_unexpected_error", source_id=source_id, job_id=job_id)
        run_async_blocking(lambda: _fail_job(tenant, job))
        return {"status": "failed", "error_code": "internal_error"}


@celery_app.task(name="crawl.delete_source_content", queue="crawl")  # type: ignore[misc]
def delete_source_content(tenant_id: str, source_id: str) -> dict[str, int]:
    """Removes the stored files of a deleted website source.

    The documents and chunks are already gone (the DELETE endpoint does that in one
    transaction); this reclaims disk for any linked files it downloaded.
    """
    from app.modules.ingestion.storage import document_prefix, get_file_storage

    async def _work() -> list[str]:
        async with (
            task_engine_session() as factory,
            tenant_session(UUID(tenant_id), session_factory=factory) as session,
        ):
            rows = (
                await session.execute(
                    select(Document.id).where(Document.source_id == UUID(source_id))
                )
            ).scalars()
            return [str(row) for row in rows]

    storage = get_file_storage()
    removed = 0
    for document_id in run_async_blocking(_work):
        removed += storage.delete_prefix(document_prefix(UUID(tenant_id), UUID(document_id)))
    logger.info("source_files_removed", source_id=source_id, files_removed=removed)
    return {"files_removed": removed}
