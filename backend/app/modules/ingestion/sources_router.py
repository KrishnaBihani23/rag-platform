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
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.core.tenancy import tenant_session
from app.modules.auth.deps import Principal, TenantDb, require_role
from app.modules.billing.models import Plan, Subscription
from app.modules.ingestion.crawler.safe_fetch import UnsafeUrl, validate_url
from app.modules.ingestion.crawler.urls import normalize_url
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


class JobSummary(BaseModel):
    id: UUID
    type: str
    status: str
    stats: dict[str, Any] | None
    error: str | None
    error_message: str | None
    cancel_requested: bool
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime


class SourceSummary(BaseModel):
    id: UUID
    kb_id: UUID
    type: str
    url: str | None
    status: str
    crawl_config: dict[str, Any]
    document_count: int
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


class CrawlAccepted(BaseModel):
    source_id: UUID
    job_id: UUID
    url: str
    max_pages: int
    status: str


# --- helpers ---------------------------------------------------------------


def _job_summary(job: IngestionJob) -> JobSummary:
    # `error` is stored as "code: message"; the dashboard wants the message.
    message = None
    if job.error:
        message = job.error.split(": ", 1)[1] if ": " in job.error else job.error
    return JobSummary(
        id=job.id,
        type=job.type,
        status=job.status,
        stats=dict(job.stats) if job.stats else None,
        error=job.error,
        error_message=message,
        cancel_requested=bool(job.cancel_requested),
        started_at=job.started_at,
        finished_at=job.finished_at,
        created_at=job.created_at,
    )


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
        requested = payload.max_pages or plan_limit or 50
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

    summaries = []
    for source in sources:
        job = await _latest_job_for_source(db, source.id, source.type)
        summaries.append(
            SourceSummary(
                id=source.id,
                kb_id=source.kb_id,
                type=source.type,
                url=source.url,
                status=source.status,
                crawl_config=dict(source.crawl_config or {}),
                document_count=int(counts.get(source.id, 0)),
                last_synced_at=source.last_synced_at,
                created_at=source.created_at,
                latest_job=_job_summary(job) if job else None,
            )
        )
    return summaries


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

    return CrawlPageList(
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


@router.post("/sources/{source_id}/recrawl", status_code=status.HTTP_202_ACCEPTED)
async def recrawl_source(source_id: UUID, principal: WriterPrincipal) -> CrawlAccepted:
    """Starts a fresh crawl of an existing website source."""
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
        max_pages = int(raw_max_pages) if isinstance(raw_max_pages, int) else 50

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
        summary = _job_summary(job)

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
