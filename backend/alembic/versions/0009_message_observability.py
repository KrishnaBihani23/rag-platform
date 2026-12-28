"""0009_message_observability

Part 0 of days 12-14: make an answer re-judgeable after the fact.

Additions to `messages` and to `message_sources`:

`first_token_ms` is the latency the USER experiences - request received to the
first token leaving the server. The existing `ttft_ms` measures only the model's
own first token, which excludes embedding, retrieval and reranking, and on this
stack reranking alone is ~1.1 s. Reporting ttft_ms as "time to first token" was
therefore flattering by roughly a second and a half; both are now kept, because
the gap between them is exactly the part we control.

`config_snapshot` records the settings that produced the answer (reranker model
and depth, context k, threshold, chat model, prompt version, index version,
whether the keyword fallback fired). Without it, an answer stored today cannot be
re-judged against a config that has since been tuned - and days 13-14 exist to
tune that config. A jsonb blob rather than columns: the set of knobs changes with
every experiment, and a migration per knob is not worth it.

The (tenant_id, created_at) index serves the per-tenant time-ordered scans that
analytics and eval reporting do; the existing index is per conversation, which
does not help a question about a whole tenant's last month.

`message_sources` gains heading_path_snapshot, filename_snapshot and
text_snippet. Without them the retrieval record is unreadable by a human: it
stores a chunk_id and a document title, so reopening yesterday's conversation
showed citations with no page, no section and no text, and the near-miss rows
this release starts keeping could not answer the question they exist for - "why
was the right chunk not used?" is unanswerable if you cannot see what the chunk
said. Snapshots rather than joins, for the same reason the title already is one:
the chunk may be re-indexed or deleted, and the history must survive it.

Revision ID: 0009_message_observability
Revises: 0008_conversations
Create Date: 2026-12-26

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0009_message_observability"
down_revision: Union[str, None] = "0008_conversations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE messages
            ADD COLUMN first_token_ms integer,
            ADD COLUMN config_snapshot jsonb NOT NULL DEFAULT '{}'::jsonb;

        CREATE INDEX ix_messages_tenant_created_at
            ON messages (tenant_id, created_at DESC);

        ALTER TABLE message_sources
            ADD COLUMN heading_path_snapshot text,
            ADD COLUMN filename_snapshot text,
            ADD COLUMN text_snippet text;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE message_sources
            DROP COLUMN IF EXISTS text_snippet,
            DROP COLUMN IF EXISTS filename_snapshot,
            DROP COLUMN IF EXISTS heading_path_snapshot;

        DROP INDEX IF EXISTS ix_messages_tenant_created_at;
        ALTER TABLE messages
            DROP COLUMN IF EXISTS config_snapshot,
            DROP COLUMN IF EXISTS first_token_ms;
        """
    )
