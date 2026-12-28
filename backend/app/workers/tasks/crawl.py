"""The website crawl task, on its own Celery queue.

A crawl can take minutes: forty pages at one request every half-second, plus a
browser render or two. On the default queue that would sit in front of every file
upload from every other tenant, so crawls run on the "crawl" queue with its own
worker (see the worker-crawl service). Uploads stay responsive no matter how long
a crawl runs.

The job ends as one of three states, and the distinction is what the customer
sees:
  succeeded - everything we were allowed to fetch was indexed
  partial   - some pages failed or were blocked, but we indexed something
  failed    - nothing was indexed; the message explains why in their words
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.observability.chat import build_job_trace, finalise
from app.core.tenancy import run_async_blocking, task_engine_session, tenant_session
from app.modules.ingestion.crawler.build import build_documents
from app.modules.ingestion.crawler.crawl import PageRecord, crawl_site
from app.modules.ingestion.crawler.urls import CrawlScope
from app.modules.ingestion.models import CrawlPage, Document, IngestionJob, Source
from app.modules.ingestion.pipeline import resolve_embedder
from app.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)

# Fallback when neither the source nor the plan says otherwise.
DEFAULT_MAX_PAGES = 50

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
}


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
        blocks=[
            {"type": b.type, "text": b.text, "level": b.level, "page": b.page} for b in page.blocks
        ]
        or None,
        word_count=page.word_count,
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

        # --- claim the job and read the configuration ------------------
        async with tenant_session(tenant_id, session_factory=factory) as session:
            source = await session.scalar(select(Source).where(Source.id == source_id))
            if source is None:
                raise RuntimeError("source disappeared before the crawl started")
            crawl_config = dict(source.crawl_config or {})
            kb_id = source.kb_id
            await session.execute(
                update(IngestionJob)
                .where(IngestionJob.id == job_id)
                .values(status="running", started_at=datetime.now(UTC))
            )
            plan_max_pages = await _plan_max_pages(session)

        start_url = str(crawl_config.get("start_url") or source.url or "")
        raw_max_pages = crawl_config.get("max_pages")
        requested = int(raw_max_pages) if isinstance(raw_max_pages, int) else DEFAULT_MAX_PAGES
        # The hard cap is the SMALLER of what the customer asked for and what their
        # plan allows - never the larger.
        max_pages = max(1, min(requested, plan_max_pages or requested))

        scope = CrawlScope(
            start_url=start_url,
            include_subdomains=bool(crawl_config.get("include_subdomains", False)),
            include_patterns=_string_list(crawl_config.get("include_patterns")),
            exclude_patterns=_string_list(crawl_config.get("exclude_patterns")),
        )

        log.info("crawl_started", start_url=start_url, max_pages=max_pages)

        # ONE trace for the whole crawl, with a span per phase - never one per
        # page. A 200-page crawl is one unit of work a human cares about; per-page
        # spans would multiply the billable units by 200 and bury the question
        # anyone actually asks. The per-page detail is in crawl_pages, which is
        # queryable and free.
        trace.metadata.update({"start_url": start_url, "max_pages": max_pages, "kb_id": str(kb_id)})

        # --- phase 1 -----------------------------------------------------
        with trace.observe("crawl") as step:
            outcome = await crawl_site(scope, max_pages, settings=config, is_cancelled=cancelled)
            step.set(
                pages_seen=len(outcome.pages),
                fetched=sum(1 for p in outcome.pages if p.status == "fetched"),
                failed=sum(1 for p in outcome.pages if p.status == "failed"),
                skipped=sum(1 for p in outcome.pages if p.status == "skipped"),
            )

        # --- persist the ledger -------------------------------------------
        async with tenant_session(tenant_id, session_factory=factory) as session:
            session.add_all(
                [_page_to_row(page, tenant_id, job_id, source_id) for page in outcome.pages]
            )

        # --- phase 2 ------------------------------------------------------
        embedder = resolve_embedder()
        with trace.observe("build") as step:
            build_stats = await build_documents(
                factory,
                tenant_id=tenant_id,
                kb_id=kb_id,
                source_id=source_id,
                pages=outcome.pages,
                embedder=embedder,
                is_cancelled=cancelled,
            )
            step.set(
                documents_indexed=build_stats.documents_indexed,
                documents_unchanged=build_stats.documents_unchanged,
                duplicates=build_stats.duplicates,
                chunks=build_stats.chunks,
                embedded_tokens=build_stats.embedded_tokens,
                boilerplate_blocks_removed=build_stats.boilerplate_blocks_removed,
                build_ms=build_stats.build_ms,
                embed_ms=build_stats.embed_ms,
                model=embedder.model_name,
            )

        # --- update the ledger with what the build decided -------------------
        async with tenant_session(tenant_id, session_factory=factory) as session:
            for page in outcome.pages:
                await session.execute(
                    update(CrawlPage)
                    .where(CrawlPage.job_id == job_id, CrawlPage.url == page.url)
                    .values(
                        status=page.status,
                        reason=page.reason,
                        document_id=page.document_id,
                        word_count=page.word_count,
                        # The extracted blocks were only needed between the phases.
                        blocks=None,
                    )
                )

        # --- linked documents through the existing file pipeline -------------
        linked = 0
        if outcome.linked_documents and not outcome.cancelled:
            linked = await _queue_linked_documents(
                factory, tenant_id, kb_id, source_id, outcome.linked_documents
            )

        stats = {
            "discovered": outcome.discovered,
            "fetched_http": outcome.fetched_http,
            "fetched_browser": outcome.fetched_browser,
            "skipped_by_reason": outcome.counts_by("skipped"),
            "duplicates": build_stats.duplicates,
            "failed_by_reason": {
                **outcome.counts_by("failed"),
                **outcome.counts_by("blocked"),
            },
            "documents_indexed": build_stats.documents_indexed,
            "documents_unchanged": build_stats.documents_unchanged,
            "linked_files_queued": linked,
            "chunks": build_stats.chunks,
            "embedded_tokens": build_stats.embedded_tokens,
            "boilerplate_blocks_removed": build_stats.boilerplate_blocks_removed,
            "crawl_ms": outcome.crawl_ms,
            "build_ms": build_stats.build_ms,
            "embed_ms": build_stats.embed_ms,
        }

        status, error = _final_status(outcome, build_stats, stats)

        async with tenant_session(tenant_id, session_factory=factory) as session:
            await session.execute(
                update(IngestionJob)
                .where(IngestionJob.id == job_id)
                .values(
                    status=status,
                    finished_at=datetime.now(UTC),
                    stats=stats,
                    error=error,
                )
            )
            await session.execute(
                update(Source)
                .where(Source.id == source_id)
                .values(
                    status="ready" if status != "failed" else "failed",
                    last_synced_at=datetime.now(UTC),
                )
            )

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


def _final_status(outcome: Any, build_stats: Any, stats: dict[str, Any]) -> tuple[str, str | None]:
    """succeeded / partial / failed, plus a message written for the customer."""
    if outcome.cancelled:
        # Cancelled keeps whatever was indexed; it is not a success, and calling it
        # one would hide that the site is only partly covered.
        return "failed", "cancelled: The crawl was cancelled. Pages already added have been kept."

    failures = stats["failed_by_reason"]
    if build_stats.documents_indexed == 0 and build_stats.documents_unchanged == 0:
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
