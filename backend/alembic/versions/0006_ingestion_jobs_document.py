"""0006_ingestion_jobs_document

Day 4-5 file ingestion: an ingestion_job can now name the single document it is
processing.

Nullable, because the column does not apply to every job type: a crawl job covers
a whole site and produces many documents, so it has no one document to point at.
An upload or reindex job has exactly one.

The FK is COMPOSITE - (document_id, tenant_id) -> documents (id, tenant_id) -
like every other cross-table reference in this schema, so a job in tenant A can
never reference a document in tenant B even if application code gets it wrong.

RLS is unaffected: policies are per table, not per column, and ingestion_jobs
already has ENABLE + FORCE ROW LEVEL SECURITY and its tenant_isolation policy
from 0003. The schema-guard test re-checks that after this migration.

Revision ID: 0006_ingestion_jobs_document
Revises: 0005_auth_sessions
Create Date: 2026-12-25

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006_ingestion_jobs_document"
down_revision: Union[str, None] = "0005_auth_sessions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE ingestion_jobs
            ADD COLUMN document_id uuid,
            ADD CONSTRAINT fk_ingestion_jobs_document
                FOREIGN KEY (document_id, tenant_id)
                REFERENCES documents (id, tenant_id)
                ON DELETE CASCADE;
        """
    )
    # Every document detail view asks "what is this document's latest job?", which
    # without this is a sequential scan of the tenant's whole job history.
    op.execute(
        """
        CREATE INDEX ix_ingestion_jobs_document_id
            ON ingestion_jobs (document_id, created_at DESC)
            WHERE document_id IS NOT NULL;
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_ingestion_jobs_document_id;")
    op.execute(
        """
        ALTER TABLE ingestion_jobs
            DROP CONSTRAINT IF EXISTS fk_ingestion_jobs_document,
            DROP COLUMN IF EXISTS document_id;
        """
    )
