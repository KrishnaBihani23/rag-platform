"""0007_crawl_pages

Day 6-7 website crawling.

crawl_pages is the per-crawl ledger: one row per URL we considered, with why we
did or did not index it. It exists because "the crawl found 43 pages and indexed
12" is useless to a customer without the other 31 reasons, and because a support
question is almost always "why isn't this page in my chatbot?".

It is tenant-owned with the same protections as every other content table: RLS
ENABLE + FORCE, and COMPOSITE foreign keys so a page in tenant A can never point
at a job, source or document in tenant B.

Revision ID: 0007_crawl_pages
Revises: 0006_ingestion_jobs_document
Create Date: 2026-12-26

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007_crawl_pages"
down_revision: Union[str, None] = "0006_ingestion_jobs_document"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ingestion_jobs needs UNIQUE (id, tenant_id) to be the target of a composite
    # FK from crawl_pages; it only had a plain primary key.
    op.execute("ALTER TABLE ingestion_jobs ADD CONSTRAINT uq_ingestion_jobs_id_tenant UNIQUE (id, tenant_id);")

    # Cooperative cancellation: the task checks this between pages and phases.
    # A flag rather than a Celery revoke because a revoke kills the process mid
    # -write, losing the pages already indexed and leaving the job "running"
    # for ever.
    op.execute("ALTER TABLE ingestion_jobs ADD COLUMN cancel_requested boolean NOT NULL DEFAULT false;")

    op.execute(
        """
        CREATE TABLE crawl_pages (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            job_id uuid NOT NULL,
            source_id uuid NOT NULL,
            url text NOT NULL,
            canonical_url text,
            depth int NOT NULL DEFAULT 0,
            discovered_from text,
            status text NOT NULL DEFAULT 'queued' CHECK (
                status IN ('queued', 'fetched', 'indexed', 'skipped', 'duplicate', 'failed', 'blocked')
            ),
            reason text,
            http_status int,
            fetch_method text CHECK (fetch_method IN ('http', 'browser')),
            content_hash text,
            etag text,
            last_modified text,
            sitemap_lastmod text,
            document_id uuid,
            -- Phase 1 writes the extracted Blocks here; phase 2 reads them back.
            -- See app/modules/ingestion/crawler/crawl.py for why this is a column
            -- rather than a temp file.
            blocks jsonb,
            word_count int,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (job_id, tenant_id) REFERENCES ingestion_jobs (id, tenant_id) ON DELETE CASCADE,
            FOREIGN KEY (source_id, tenant_id) REFERENCES sources (id, tenant_id) ON DELETE CASCADE,
            FOREIGN KEY (document_id, tenant_id) REFERENCES documents (id, tenant_id) ON DELETE SET NULL
        );
        CREATE INDEX ix_crawl_pages_tenant_id ON crawl_pages (tenant_id);
        CREATE INDEX ix_crawl_pages_job_id ON crawl_pages (job_id, status);
        CREATE INDEX ix_crawl_pages_source_id ON crawl_pages (source_id, status);
        -- One row per URL per job: the crawl frontier dedupes against this.
        CREATE UNIQUE INDEX ux_crawl_pages_job_url ON crawl_pages (job_id, url);
        CREATE TRIGGER trg_crawl_pages_updated_at
            BEFORE UPDATE ON crawl_pages
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # Same protections as every other tenant-owned table. FORCE matters because
    # rag_owner owns the table and would otherwise be exempt from its own policy.
    op.execute(
        """
        ALTER TABLE crawl_pages ENABLE ROW LEVEL SECURITY;
        ALTER TABLE crawl_pages FORCE ROW LEVEL SECURITY;
        CREATE POLICY tenant_isolation ON crawl_pages
            USING (tenant_id = app_current_tenant())
            WITH CHECK (tenant_id = app_current_tenant());
        GRANT SELECT, INSERT, UPDATE, DELETE ON crawl_pages TO rag_app;
        """
    )

    # A website page is identified by its canonical URL within its source, so a
    # recrawl updates the existing document instead of inserting a second copy.
    # Partial, like the file hash index, so a deleted document frees its URL.
    op.execute(
        """
        CREATE UNIQUE INDEX ux_documents_source_canonical_url
            ON documents (source_id, canonical_url)
            WHERE deleted_at IS NULL AND canonical_url IS NOT NULL;
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ux_documents_source_canonical_url;")
    op.execute("DROP TABLE IF EXISTS crawl_pages;")
    op.execute("ALTER TABLE ingestion_jobs DROP COLUMN IF EXISTS cancel_requested;")
    op.execute("ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS uq_ingestion_jobs_id_tenant;")
