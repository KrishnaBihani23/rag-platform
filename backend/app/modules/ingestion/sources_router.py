"""Website sources: create, list, inspect pages, recrawl, cancel, delete.

Like every other tenant-scoped router here, the session comes with the RLS context
already applied, so another tenant's id is invisible rather than forbidden - which
is why every "not yours" case is the same 404.

The one endpoint that needs extra care is the create: the URL comes straight from
a customer, so it is validated against the FULL SSRF rules before anything is
written. Validating at crawl time only would still be safe, but the customer would
save a source, wait, and then be told it was never going to work.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.tenancy import tenant_session
from app.modules.auth.deps import Principal, TenantDb, require_role
from app.modules.billing.models import Plan, Subscription
from app.modules.ingestion.crawler.coverage import coverage_summary
from app.modules.ingestion.crawler.safe_fetch import UnsafeUrl, validate_url
from app.modules.ingestion.crawler.urls import CrawlScope, normalize_url
from app.modules.ingestion.jobs import JobSummary, job_summary
from app.modules.ingestion.models import (
    Chunk,
    CrawlPage,
    Document,
    IngestionJob,
    KnowledgeBase,
    Source,
)

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["sources"])

WRITE_ROLES = ("owner", "admin")
WriterPrincipal = Annotated[Principal, Depends(require_role(*WRITE_ROLES))]

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200

# Reasons translated for the dashboard. The API returns the machine-readable code
# as well, so a client can choose its own words.
REASON_LABELS: dict[str, str] = {
    "robots_disallowed": "Blocked by robots.txt",
    "filtered": "Not a readable page",
    "excluded_by_pattern": "Excluded by your rules",
    "not_included_by_pattern": "Outside your include rules",
    "crawl_trap": "Skipped (endless calendar or repeating link)",
    "offsite_redirect": "Redirects to another website",
    "too_large": "Page too large to read",
    "not_html": "Not a web page",
    "thin_content": "Too little text",
    "cloudflare_challenge": "Website blocked our crawler",
    "timeout": "Website did not respond in time",
    "http_404": "Page not found",
    "http_5xx": "Website error",
    "private_address": "Points to a private network",
    "internal_host": "Points to a private network",
    "dns_failed": "Web address could not be found",
    "dns_nxdomain": "Web address could not be found",
    "dns_unavailable": "Could not be reached just now",
    "is_document": "Read as a document, not a web page",
    "page_limit": "Found, but over the page limit",
    "depth_limit": "Too deep in the website",
    "different_website": "Not on your own website",
    "fetch_failed": "Could not be reached",
    "too_many_redirects": "Too many redirects",
}


def describe_reason(reason: str | None) -> str | None:
    """Plain words for a reason code, including the duplicate_of:<url> form."""
    if not reason:
        return None
    if reason.startswith("duplicate_of:"):
        return f"Duplicate of {reason.split(':', 1)[1]}"
    if reason.startswith("near_duplicate_of:"):
        return f"Nearly identical to {reason.split(':', 1)[1]}"
    if reason.startswith("http_"):
        return REASON_LABELS.get(reason, f"Website returned {reason.removeprefix('http_')}")
    return REASON_LABELS.get(reason, reason.replace("_", " ").capitalize())


# --- request/response models ---------------------------------------------


class WebsiteSourceRequest(BaseModel):
    url: str = Field(min_length=4, max_length=2048)
    max_pages: int | None = Field(default=None, ge=1, le=5000)
    include_patterns: list[str] = Field(default_factory=list, max_length=50)
    exclude_patterns: list[str] = Field(default_factory=list, max_length=50)
    include_subdomains: bool = False

    @field_validator("url")
    @classmethod
    def _add_scheme(cls, value: str) -> str:
        """Accepts "example.com" the way a browser's address bar does.

        Institute owners type their domain, not a URL. Defaulting to https is both
        the right guess and the safer one.
        """
        value = value.strip()
        if not value:
            raise ValueError("A web address is required.")
        if "://" not in value:
            value = f"https://{value}"
        return value


class SourceSummary(BaseModel):
    id: UUID
    kb_id: UUID
    type: str
    url: str | None
    status: str
    crawl_config: dict[str, Any]
    # ONE definition of each word, shared by the card, the drawer and the API.
    # The old card said "78 pages in your chatbot - 63 pages added, some pages
    # skipped", which was three numbers counting three different things and a
    # fourth that was not a number. See crawler/coverage.py.
    document_count: int
    web_page_count: int = 0
    file_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    last_synced_at: datetime | None
    created_at: datetime
    latest_job: JobSummary | None


class CrawlPageSummary(BaseModel):
    id: UUID
    url: str
    canonical_url: str | None
    depth: int
    status: str
    reason: str | None
    reason_label: str | None
    http_status: int | None
    fetch_method: str | None
    word_count: int | None
    document_id: UUID | None
    created_at: datetime


class CrawlPageList(BaseModel):
    items: list[CrawlPageSummary]
    total: int
    limit: int
    offset: int
    # Counts per reason in plain words, with the action that fixes each. Answers
    # "why isn't my fee page in there?" without the owner reading 140 rows.
    coverage: list[dict[str, Any]] = Field(default_factory=list)


class CrawlAccepted(BaseModel):
    source_id: UUID
    job_id: UUID
    url: str
    max_pages: int
    status: str


class AddPagesRequest(BaseModel):
    """Specific URLs to add to an existing website source.

    Capped at 20 per request: this is "I know the page you missed", not a second
    crawler. More than twenty means the crawl itself needs a higher page limit.
    """

    urls: list[str] = Field(min_length=1, max_length=20)


class AddedPage(BaseModel):
    url: str
    status: str
    reason: str | None = None
    reason_label: str | None = None
    document_id: UUID | None = None


class AddPagesResult(BaseModel):
    added: int
    documents_queued: int
    pages: list[AddedPage]


class ReadMoreRequest(BaseModel):
    """Raises the page limit and crawls again from where the last crawl stopped."""

    max_pages: int = Field(ge=1, le=5000)


# --- helpers ---------------------------------------------------------------


async def _latest_job_for_source(
    db: AsyncSession, source_id: UUID, source_type: str | None = None
) -> IngestionJob | None:
    """The most recent job that describes this source's own work.

    Scoped by type for a website, because a PDF linked from a crawled page becomes
    an `upload` job under the WEBSITE source - correct, but showing "upload
    succeeded" as a website's status would tell the customer nothing about the
    crawl they are waiting on.
    """
    query = select(IngestionJob).where(IngestionJob.source_id == source_id)
    if source_type == "website":
        query = query.where(IngestionJob.type.in_(("crawl", "resync")))
    job: IngestionJob | None = await db.scalar(
        query.order_by(IngestionJob.created_at.desc()).limit(1)
    )
    return job


async def _require_source(db: AsyncSession, source_id: UUID) -> Source:
    """The source, or 404. A soft-deleted one is gone as far as the API cares -
    recrawling or re-reading something the customer deleted would be worse than
    a 404."""
    source = await db.scalar(
        select(Source).where(Source.id == source_id, Source.deleted_at.is_(None))
    )
    if source is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source not found.")
    return source


async def _plan_max_pages(db: AsyncSession) -> int | None:
    limits = await db.scalar(
        select(Plan.limits).join(Subscription, Subscription.plan_id == Plan.id).limit(1)
    )
    if not isinstance(limits, dict):
        return None
    value = limits.get("max_pages")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


async def _has_running_crawl(db: AsyncSession, source_id: UUID) -> bool:
    running = await db.scalar(
        select(IngestionJob.id)
        .where(
            IngestionJob.source_id == source_id,
            IngestionJob.type.in_(("crawl", "resync")),
            IngestionJob.status.in_(("queued", "running")),
        )
        .limit(1)
    )
    return running is not None


# --- endpoints ---------------------------------------------------------------


@router.post("/knowledge-bases/{kb_id}/sources/website", status_code=status.HTTP_202_ACCEPTED)
async def create_website_source(
    kb_id: UUID, payload: WebsiteSourceRequest, principal: WriterPrincipal
) -> CrawlAccepted:
    """Registers a website and starts the first crawl."""
    assert principal.tenant_id is not None
    tenant_id = principal.tenant_id

    # Validated BEFORE anything is saved: a private or malformed address is the
    # customer's typo to fix now, not a crawl failure to discover in five minutes.
    #
    # allow_private_host matches what the crawl itself will do: this is the
    # request to crawl this exact host at top level, so an allowlisted host must
    # pass here too, or the source could never be added in the first place. It
    # changes nothing for any host not on the allowlist, and the allowlist is
    # empty in production by configuration and refused there by startup.
    try:
        validate_url(payload.url, allow_private_host=True)
    except UnsafeUrl as exc:
        raise AppError(
            status.HTTP_400_BAD_REQUEST, exc.reason, exc.message, {"url": payload.url}
        ) from exc

    start_url = normalize_url(payload.url)

    async with tenant_session(tenant_id, principal.user_id) as session:
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        )
        if knowledge_base is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found."
            )

        plan_limit = await _plan_max_pages(session)
        # The DEFAULT is the configured starting point, not the plan ceiling.
        # Defaulting to the ceiling meant an owner who wanted 30 pages started a
        # 500-page crawl and then cancelled it.
        requested = payload.max_pages or get_settings().crawl_default_max_pages
        if plan_limit is not None and requested > plan_limit:
            raise AppError(
                status.HTTP_403_FORBIDDEN,
                "plan_limit_reached",
                f"Your plan allows {plan_limit} pages per website. Reduce the page "
                "limit or upgrade your plan.",
                {"max_pages": plan_limit},
            )
        max_pages = min(requested, plan_limit or requested)

        existing = await session.scalar(
            select(Source).where(
                Source.kb_id == kb_id, Source.type == "website", Source.url == start_url
            )
        )
        if existing is not None:
            raise AppError(
                status.HTTP_409_CONFLICT,
                "duplicate_source",
                "This website has already been added.",
                {"source_id": str(existing.id)},
            )

        source = Source(
            tenant_id=tenant_id,
            kb_id=kb_id,
            type="website",
            url=start_url,
            crawl_config={
                "start_url": start_url,
                "max_pages": max_pages,
                "include_patterns": payload.include_patterns,
                "exclude_patterns": payload.exclude_patterns,
                "include_subdomains": payload.include_subdomains,
            },
            status="pending",
        )
        session.add(source)
        await session.flush()

        job = IngestionJob(
            tenant_id=tenant_id,
            source_id=source.id,
            document_id=None,
            type="crawl",
            status="queued",
            stats=None,
            error=None,
            cancel_requested=False,
        )
        session.add(job)
        await session.flush()
        source_id, job_id = source.id, job.id

    # Enqueued only after the transaction above committed, for the same reason
    # uploads are: a worker that starts first would not find the source.
    from app.workers.tasks.crawl import crawl_website

    crawl_website.delay(str(tenant_id), str(source_id), str(job_id))
    logger.info(
        "crawl_queued",
        tenant_id=str(tenant_id),
        source_id=str(source_id),
        job_id=str(job_id),
        url=start_url,
        max_pages=max_pages,
    )

    return CrawlAccepted(
        source_id=source_id,
        job_id=job_id,
        url=start_url,
        max_pages=max_pages,
        status="queued",
    )


@router.get("/knowledge-bases/{kb_id}/sources")
async def list_sources(kb_id: UUID, db: TenantDb) -> list[SourceSummary]:
    """Every source in this knowledge base - files and websites alike."""
    knowledge_base = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if knowledge_base is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found."
        )

    sources = (
        (
            await db.execute(
                select(Source)
                .where(Source.kb_id == kb_id, Source.deleted_at.is_(None))
                .order_by(Source.created_at)
            )
        )
        .scalars()
        .all()
    )

    count_rows = (
        await db.execute(
            select(Document.source_id, func.count())
            .where(Document.kb_id == kb_id, Document.deleted_at.is_(None))
            .group_by(Document.source_id)
        )
    ).all()
    counts: dict[UUID, int] = {row[0]: int(row[1]) for row in count_rows}

    # Web pages vs files, counted from the documents themselves rather than from
    # the crawl ledger: the ledger belongs to one job, and the card is about what
    # is in the chatbot right now - which includes documents from earlier crawls
    # and anything uploaded by hand.
    # The jsonb accessor is built ONCE and reused in both the select list and the
    # GROUP BY. Writing `Document.metadata_["kind"].astext` twice produces two
    # different bind parameters for the key, and Postgres then rejects the query
    # because the grouped expression is not textually the one selected.
    kind_expr = text("documents.metadata ->> 'kind'")
    kind_rows = (
        await db.execute(
            select(Document.source_id, kind_expr, func.count())
            .where(Document.kb_id == kb_id, Document.deleted_at.is_(None))
            .group_by(Document.source_id, kind_expr)
        )
    ).all()
    web_counts: dict[UUID, int] = {}
    file_counts: dict[UUID, int] = {}
    for source_id_value, kind, count in kind_rows:
        bucket = web_counts if kind in ("html", "site_information") else file_counts
        bucket[source_id_value] = bucket.get(source_id_value, 0) + int(count)

    summaries = []
    for source in sources:
        job = await _latest_job_for_source(db, source.id, source.type)
        # Skipped and failed describe the LATEST crawl, not every crawl there has
        # ever been, and the job already counted them - so they are read from its
        # stats rather than re-aggregated out of the ledger.
        skipped, failed = _skipped_and_failed(job)
        summaries.append(
            SourceSummary(
                id=source.id,
                kb_id=source.kb_id,
                type=source.type,
                url=source.url,
                status=source.status,
                crawl_config=dict(source.crawl_config or {}),
                document_count=int(counts.get(source.id, 0)),
                web_page_count=int(web_counts.get(source.id, 0)),
                file_count=int(file_counts.get(source.id, 0)),
                skipped_count=skipped,
                failed_count=failed,
                last_synced_at=source.last_synced_at,
                created_at=source.created_at,
                latest_job=job_summary(job) if job else None,
            )
        )
    return summaries


def _skipped_and_failed(job: IngestionJob | None) -> tuple[int, int]:
    """(skipped, failed) from a crawl job's stats, in the shared vocabulary.

    Duplicates count as skipped, because that is what they are to the owner: a
    page we decided not to add. `is_document` does NOT count as skipped - it was
    read, as a document, and appears in the documents figure instead. Counting it
    twice is how "78 pages - 63 added, some skipped" came about.
    """
    stats = dict(job.stats or {}) if job else {}
    skipped_map = stats.get("skipped_by_reason")
    failed_map = stats.get("failed_by_reason")
    skipped = 0
    if isinstance(skipped_map, dict):
        skipped = sum(
            int(value)
            for key, value in skipped_map.items()
            if key not in ("is_document", "page_limit", "depth_limit")
        )
    duplicates = stats.get("duplicates")
    if isinstance(duplicates, int):
        skipped += duplicates
    failed = 0
    if isinstance(failed_map, dict):
        failed = sum(int(value) for value in failed_map.values())
    return skipped, failed


@router.get("/sources/{source_id}/pages")
async def list_source_pages(
    source_id: UUID,
    db: TenantDb,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> CrawlPageList:
    """The crawl ledger: every URL considered, and what became of it."""
    await _require_source(db, source_id)

    conditions = [CrawlPage.source_id == source_id]
    if status_filter:
        conditions.append(CrawlPage.status == status_filter)

    total = int(
        await db.scalar(select(func.count()).select_from(CrawlPage).where(*conditions)) or 0
    )
    rows = (
        (
            await db.execute(
                select(CrawlPage)
                .where(*conditions)
                .order_by(CrawlPage.status, CrawlPage.url)
                .limit(limit)
                .offset(offset)
            )
        )
        .scalars()
        .all()
    )

    # Coverage is computed over the WHOLE ledger for this source, not the page of
    # rows being returned: "120 pages over the limit" is the answer even when the
    # reader is looking at rows 1-50.
    reason_rows = (
        await db.execute(
            select(CrawlPage.reason, func.count())
            .where(CrawlPage.source_id == source_id, CrawlPage.status != "indexed")
            .group_by(CrawlPage.reason)
        )
    ).all()
    coverage = coverage_summary(
        {str(reason): int(count) for reason, count in reason_rows if reason}
    )

    return CrawlPageList(
        coverage=coverage,
        items=[
            CrawlPageSummary(
                id=row.id,
                url=row.url,
                canonical_url=row.canonical_url,
                depth=row.depth,
                status=row.status,
                reason=row.reason,
                reason_label=describe_reason(row.reason),
                http_status=row.http_status,
                fetch_method=row.fetch_method,
                word_count=row.word_count,
                document_id=row.document_id,
                created_at=row.created_at,
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("/sources/{source_id}/pages", status_code=status.HTTP_202_ACCEPTED)
async def add_source_pages_endpoint(
    source_id: UUID, payload: AddPagesRequest, principal: WriterPrincipal
) -> CrawlAccepted:
    """Adds specific pages to a website source, depth limit and page cap aside.

    The answer to "why isn't my fee structure in there?" when the reason is that
    it was six clicks deep or past the page limit. Every other rule still applies:
    same site, the full SSRF validation, and the site's own robots.txt.

    Runs as a job rather than inline because twenty URLs at one polite request
    every half-second is half a minute of fetching, and the drawer already knows
    how to show a job's ledger.
    """
    assert principal.tenant_id is not None
    tenant_id = principal.tenant_id

    async with tenant_session(tenant_id, principal.user_id) as session:
        source = await _require_source(session, source_id)
        if source.type != "website":
            raise AppError(
                status.HTTP_409_CONFLICT,
                "not_a_website",
                "Pages can only be added to a website source.",
            )
        if await _has_running_crawl(session, source_id):
            raise AppError(
                status.HTTP_409_CONFLICT,
                "crawl_already_running",
                "A crawl of this website is already running. Wait for it to finish, "
                "or cancel it first.",
            )

        crawl_config = dict(source.crawl_config or {})
        start_url = str(crawl_config.get("start_url") or source.url or "")
        scope = CrawlScope(
            start_url=start_url,
            include_subdomains=bool(crawl_config.get("include_subdomains", False)),
        )

        # Both checks happen BEFORE anything is queued, so a wrong link is an
        # error the owner can fix while looking at it rather than a job that
        # fails in a minute's time.
        cleaned: list[str] = []
        for raw in payload.urls:
            candidate = raw.strip()
            if "://" not in candidate:
                candidate = f"https://{candidate}"
            try:
                normalised = normalize_url(candidate)
            except Exception as exc:  # noqa: BLE001
                raise AppError(
                    status.HTTP_400_BAD_REQUEST,
                    "bad_url",
                    f"{raw} is not a web address.",
                    {"url": raw},
                ) from exc
            if not scope.is_same_site(normalised):
                raise AppError(
                    status.HTTP_400_BAD_REQUEST,
                    "different_website",
                    f"{raw} is not on {scope.start_host}. You can only add pages from "
                    "your own website.",
                    {"url": raw},
                )
            try:
                validate_url(normalised, allow_private_host=True)
            except UnsafeUrl as exc:
                raise AppError(
                    status.HTTP_400_BAD_REQUEST, exc.reason, exc.message, {"url": raw}
                ) from exc
            if normalised not in cleaned:
                cleaned.append(normalised)

        job = IngestionJob(
            tenant_id=tenant_id,
            source_id=source_id,
            document_id=None,
            type="add_pages",
            status="queued",
            stats=None,
            error=None,
            cancel_requested=False,
        )
        session.add(job)
        await session.flush()
        job_id = job.id

    from app.workers.tasks.crawl import add_source_pages

    add_source_pages.delay(str(tenant_id), str(source_id), str(job_id), cleaned)
    logger.info(
        "add_pages_queued",
        tenant_id=str(tenant_id),
        source_id=str(source_id),
        job_id=str(job_id),
        count=len(cleaned),
    )

    return CrawlAccepted(
        source_id=source_id,
        job_id=job_id,
        url=start_url,
        max_pages=len(cleaned),
        status="queued",
    )


@router.post("/sources/{source_id}/recrawl", status_code=status.HTTP_202_ACCEPTED)
async def recrawl_source(
    source_id: UUID,
    principal: WriterPrincipal,
    payload: ReadMoreRequest | None = None,
) -> CrawlAccepted:
    """Starts a fresh crawl of an existing website source.

    With `max_pages` this is the "Read more pages" action: the limit is raised and
    the crawl runs again. It is not a resume - the frontier is rebuilt - but it is
    not expensive either, because a page whose content hash and index version are
    unchanged is neither re-chunked nor re-embedded, so the pages already added
    cost one conditional fetch each and nothing else.
    """
    assert principal.tenant_id is not None
    tenant_id = principal.tenant_id

    async with tenant_session(tenant_id, principal.user_id) as session:
        source = await _require_source(session, source_id)
        if source.type != "website":
            raise AppError(
                status.HTTP_409_CONFLICT,
                "not_a_website",
                "Only website sources can be recrawled.",
            )
        if await _has_running_crawl(session, source_id):
            raise AppError(
                status.HTTP_409_CONFLICT,
                "crawl_already_running",
                "A crawl of this website is already running. Wait for it to finish, "
                "or cancel it first.",
            )

        crawl_config = dict(source.crawl_config or {})
        job = IngestionJob(
            tenant_id=tenant_id,
            source_id=source_id,
            document_id=None,
            type="crawl",
            status="queued",
            stats=None,
            error=None,
            cancel_requested=False,
        )
        session.add(job)
        await session.execute(update(Source).where(Source.id == source_id).values(status="pending"))
        await session.flush()
        job_id = job.id
        start_url = str(crawl_config.get("start_url") or source.url or "")
        raw_max_pages = crawl_config.get("max_pages")
        max_pages = (
            int(raw_max_pages)
            if isinstance(raw_max_pages, int)
            else get_settings().crawl_default_max_pages
        )
        if payload is not None:
            plan_limit = await _plan_max_pages(session)
            if plan_limit is not None and payload.max_pages > plan_limit:
                raise AppError(
                    status.HTTP_403_FORBIDDEN,
                    "plan_limit_reached",
                    f"Your plan allows {plan_limit} pages per website. Reduce the page "
                    "limit or upgrade your plan.",
                    {"max_pages": plan_limit},
                )
            max_pages = payload.max_pages
            crawl_config["max_pages"] = max_pages
            await session.execute(
                update(Source).where(Source.id == source_id).values(crawl_config=crawl_config)
            )

    from app.workers.tasks.crawl import crawl_website

    crawl_website.delay(str(tenant_id), str(source_id), str(job_id))
    logger.info("recrawl_queued", source_id=str(source_id), job_id=str(job_id))

    return CrawlAccepted(
        source_id=source_id,
        job_id=job_id,
        url=start_url,
        max_pages=max_pages,
        status="queued",
    )


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: UUID, principal: WriterPrincipal) -> JobSummary:
    """Asks a running job to stop.

    Cooperative: the task checks the flag between pages and between phases, so
    everything already indexed is kept. A hard revoke would kill the worker
    mid-write and leave the job "running" for ever.
    """
    assert principal.tenant_id is not None

    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        job = await session.scalar(select(IngestionJob).where(IngestionJob.id == job_id))
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        if job.status not in ("queued", "running"):
            raise AppError(
                status.HTTP_409_CONFLICT,
                "job_not_running",
                f"This job has already finished ({job.status}).",
            )
        await session.execute(
            update(IngestionJob).where(IngestionJob.id == job_id).values(cancel_requested=True)
        )
        await session.flush()
        job = await session.scalar(select(IngestionJob).where(IngestionJob.id == job_id))
        assert job is not None
        summary = job_summary(job)

    logger.info("job_cancel_requested", job_id=str(job_id))
    return summary


@router.delete("/sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_source(source_id: UUID, principal: WriterPrincipal) -> None:
    """Soft-deletes the source's documents and hard-deletes their chunks.

    The chunks go immediately, in the same transaction, because they are the part
    that is actually reachable: while a chunk exists the bot can still quote it, so
    "removed" has to mean "no longer retrievable" by the time this returns.
    """
    assert principal.tenant_id is not None
    tenant_id = principal.tenant_id

    async with tenant_session(tenant_id, principal.user_id) as session:
        await _require_source(session, source_id)

        document_ids = list(
            (
                await session.execute(
                    select(Document.id).where(
                        Document.source_id == source_id, Document.deleted_at.is_(None)
                    )
                )
            ).scalars()
        )
        if document_ids:
            await session.execute(delete(Chunk).where(Chunk.document_id.in_(document_ids)))
            await session.execute(
                update(Document)
                .where(Document.id.in_(document_ids))
                .values(status="deleted", deleted_at=datetime.now(UTC))
            )
        # Soft-deleted, NOT 'failed'. Marking it failed was a real bug: 'failed'
        # means "the crawl broke", so a website the customer deliberately removed
        # came back in the dashboard as an error they could not clear, and it
        # stayed in every source list forever.
        await session.execute(
            update(Source)
            .where(Source.id == source_id)
            .values(status="deleted", deleted_at=datetime.now(UTC))
        )

    from app.workers.tasks.crawl import delete_source_content

    delete_source_content.delay(str(tenant_id), str(source_id))
    logger.info(
        "source_deleted",
        source_id=str(source_id),
        documents=len(document_ids),
    )
