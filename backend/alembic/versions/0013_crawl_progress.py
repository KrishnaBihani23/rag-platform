"""0013_crawl_progress

Live progress, incremental building, per-page timings and coverage reasons.

WHY A STAGE COLUMN AND NOT A DERIVED ONE. The crawl card showed Found/Read/Added
= 0 for minutes on a real college site with no sitemap, because the first minute
of a crawl is robots.txt, a sitemap probe and link discovery - all real work, none
of it visible in any counter. The owner cannot tell "working" from "stuck", and
"stuck" is what they assume. A coarse stage is the cheapest honest answer, and it
has to be written by the worker as it moves, because nothing else knows.

WHY TIMINGS PER PAGE. "Crawling is slow" was the report; 7 s/page was the
measurement; the browser fallback with a 20 s timeout was the cause. None of that
was knowable from the job stats, which carried one crawl_ms for the whole run.
fetch_ms/browser_ms/extract_ms per page make the next such question a query
rather than a guess.

WHY 'cancelled' IS A JOB STATUS NOW. Cancel used to be recorded as 'failed' with
a message, which is a lie once pages are indexed incrementally: a cancelled crawl
that added 40 pages succeeded at adding 40 pages. The owner's next decision
("read more" vs "try again") depends on telling those apart.

Revision ID: 0013_crawl_progress
Revises: 0012_widget
Create Date: 2027-01-01

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0013_crawl_progress"
down_revision: Union[str, None] = "0012_widget"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_STAGES = (
    "queued",
    "checking_robots",
    "reading_sitemap",
    "discovering",
    "reading_pages",
    "processing",
    "finishing",
    "done",
)


def upgrade() -> None:
    stages = ", ".join(f"'{stage}'" for stage in _STAGES)
    op.execute(
        f"""
        ALTER TABLE ingestion_jobs
            ADD COLUMN stage text,
            -- Denormalised counters, written as the crawl moves. The dashboard
            -- polls this row every 3 s; deriving them from crawl_pages on every
            -- poll would be three aggregate scans per crawl per viewer.
            ADD COLUMN pages_found int NOT NULL DEFAULT 0,
            ADD COLUMN pages_read int NOT NULL DEFAULT 0,
            ADD COLUMN pages_added int NOT NULL DEFAULT 0,
            ADD COLUMN pages_target int;

        ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_stage_check
            CHECK (stage IS NULL OR stage IN ({stages}));

        ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_status_check;
        ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_status_check
            CHECK (status IN ('queued', 'running', 'succeeded', 'partial', 'failed', 'cancelled'));

        -- "Add a specific page" is a job of its own: it fetches exactly the URLs
        -- an owner named, follows no links and applies no depth limit, so calling
        -- it a crawl would make every crawl statistic a lie.
        ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_type_check;
        ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_type_check
            CHECK (type IN ('crawl', 'upload', 'resync', 'reindex', 'add_pages'));

        ALTER TABLE crawl_pages
            ADD COLUMN fetch_ms int,
            ADD COLUMN browser_ms int,
            ADD COLUMN extract_ms int;

        -- "Pages found but not read because of the limit" are recorded as real
        -- rows so "Read more pages" can continue from them instead of
        -- rediscovering the whole site. That makes the frontier itself a
        -- queryable artefact, which is also how the Coverage panel can say
        -- "120 more pages found".
        CREATE INDEX ix_crawl_pages_reason ON crawl_pages (source_id, reason)
            WHERE reason IS NOT NULL;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP INDEX IF EXISTS ix_crawl_pages_reason;

        ALTER TABLE crawl_pages
            DROP COLUMN IF EXISTS extract_ms,
            DROP COLUMN IF EXISTS browser_ms,
            DROP COLUMN IF EXISTS fetch_ms;

        DELETE FROM ingestion_jobs WHERE type = 'add_pages';
        ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_type_check;
        ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_type_check
            CHECK (type IN ('crawl', 'upload', 'resync', 'reindex'));

        ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_status_check;
        ALTER TABLE ingestion_jobs ADD CONSTRAINT ingestion_jobs_status_check
            CHECK (status IN ('queued', 'running', 'succeeded', 'partial', 'failed'));

        ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_stage_check;
        ALTER TABLE ingestion_jobs
            DROP COLUMN IF EXISTS pages_target,
            DROP COLUMN IF EXISTS pages_added,
            DROP COLUMN IF EXISTS pages_read,
            DROP COLUMN IF EXISTS pages_found,
            DROP COLUMN IF EXISTS stage;
        """
    )
