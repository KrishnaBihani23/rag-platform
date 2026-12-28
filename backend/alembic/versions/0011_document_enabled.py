"""0011_document_enabled

Day 14 follow-ups.

`documents.enabled` is the stale-content switch. Day 14 found that the demo
corpus's superseded 2025 fee circular reached the context window at reranked
position 5, and the bot answered correctly only because both documents happened
to label their year in the text. Deleting the old page is not what an institute
wants - they keep it for their own records - so the fix is a per-document switch
that takes it out of retrieval while leaving it in the library.

Disabled is enforced in SQL on every retrieval path, on top of RLS and on top of
`deleted_at`, for the same reason those filters are explicit: if a future caller
reaches retrieval without the filter, it should return nothing rather than
something superseded.

`sources.deleted_at` fixes a real bug. DELETE /sources/{id} removed the
documents and chunks but left the source row at status 'failed' - a state that
means "the crawl broke", so a deleted website appeared in the dashboard as a
failure the customer could not clear. There was no 'deleted' status to use and
no deleted_at to set; now there is, and soft-deleted sources are filtered out of
every list.

Revision ID: 0011_document_enabled
Revises: 0010_evaluation
Create Date: 2026-12-28

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011_document_enabled"
down_revision: Union[str, None] = "0010_evaluation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE documents
            ADD COLUMN enabled boolean NOT NULL DEFAULT true;

        -- Retrieval filters on (tenant_id, kb_id, index_version) and now also on
        -- enabled; a partial index keeps the common case - everything enabled -
        -- from paying for the column.
        CREATE INDEX ix_documents_enabled
            ON documents (kb_id, tenant_id)
            WHERE enabled AND deleted_at IS NULL;

        ALTER TABLE sources
            ADD COLUMN deleted_at timestamptz;

        ALTER TABLE sources DROP CONSTRAINT IF EXISTS sources_status_check;
        ALTER TABLE sources ADD CONSTRAINT sources_status_check
            CHECK (status IN ('pending', 'processing', 'ready', 'failed', 'deleted'));

        CREATE INDEX ix_sources_live
            ON sources (kb_id, tenant_id)
            WHERE deleted_at IS NULL;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP INDEX IF EXISTS ix_sources_live;
        ALTER TABLE sources DROP CONSTRAINT IF EXISTS sources_status_check;
        ALTER TABLE sources ADD CONSTRAINT sources_status_check
            CHECK (status IN ('pending', 'processing', 'ready', 'failed'));
        ALTER TABLE sources DROP COLUMN IF EXISTS deleted_at;

        DROP INDEX IF EXISTS ix_documents_enabled;
        ALTER TABLE documents DROP COLUMN IF EXISTS enabled;
        """
    )
