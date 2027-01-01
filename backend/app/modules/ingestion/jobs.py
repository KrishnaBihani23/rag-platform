"""One shape for an ingestion job, wherever it is read.

There used to be two `JobSummary` models - one in documents_router, one in
sources_router - with the same name, nearly the same fields and no connection
between them. They drifted, silently and in the worst possible way: the crawl
progress fields were added to one of them, the dashboard polls
`GET /jobs/{id}`, and that route is served by the OTHER one. The card showed no
stage at all and nothing failed anywhere.

So there is one model, here, and both routers import it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from app.modules.ingestion.models import IngestionJob

# What the crawl card says while a crawl runs. Written for an institute owner,
# not an engineer: "Reading the sitemap" is something they can picture,
# "discovering" is not. The counters are separate fields so the frontend can
# render "Reading pages (23 of 50)".
STAGE_LABELS: dict[str, str] = {
    "queued": "Waiting to start\u2026",
    "checking_robots": "Checking the website's rules\u2026",
    "reading_sitemap": "Reading the sitemap\u2026",
    "discovering": "Finding pages\u2026",
    "reading_pages": "Reading pages\u2026",
    "processing": "Adding pages to your chatbot\u2026",
    "finishing": "Finishing up\u2026",
    "done": "Done",
}


class JobSummary(BaseModel):
    id: UUID
    type: str
    status: str
    document_id: UUID | None = None
    stats: dict[str, Any] | None
    error: str | None
    # `error` is stored as "code: message"; the dashboard shows only the message.
    error_message: str | None = None
    cancel_requested: bool = False
    # Live progress. A crawl without a sitemap spends its first minute on
    # robots.txt, a sitemap probe and link discovery - real work that moves no
    # counter - and a card reading 0/0/0 for a minute looks stuck to the only
    # person who can tell the difference.
    stage: str | None = None
    stage_label: str | None = None
    pages_found: int = 0
    pages_read: int = 0
    pages_added: int = 0
    pages_target: int | None = None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime


def job_summary(job: IngestionJob) -> JobSummary:
    message = None
    if job.error:
        message = job.error.split(": ", 1)[1] if ": " in job.error else job.error
    return JobSummary(
        id=job.id,
        type=job.type,
        status=job.status,
        document_id=job.document_id,
        stats=dict(job.stats) if job.stats else None,
        error=job.error,
        error_message=message,
        cancel_requested=bool(job.cancel_requested),
        stage=job.stage,
        stage_label=STAGE_LABELS.get(job.stage or ""),
        pages_found=job.pages_found or 0,
        pages_read=job.pages_read or 0,
        pages_added=job.pages_added or 0,
        pages_target=job.pages_target,
        started_at=job.started_at,
        finished_at=job.finished_at,
        created_at=job.created_at,
    )
