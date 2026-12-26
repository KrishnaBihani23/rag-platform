"""0008_conversations

Days 8-11: the RAG answer engine's record of what it was asked and what it said.

Three tables. The shape of `messages` is deliberately wide: every answer carries
its own timings, token counts, cost and status, because the first question asked
of any RAG system in production is "why did it say that, and what did it cost?"
and reconstructing it later from logs is hopeless.

message_sources records the retrieval that produced an answer - every candidate
that reached the context, with its dense, keyword and rerank scores, and whether
the model actually cited it. chunk_id and document_id are PLAIN uuids with no
foreign key, on purpose: a customer deleting a document must not break the
history of what the bot told someone last month, and a snapshot of the title and
URL is kept for the same reason.

Revision ID: 0008_conversations
Revises: 0007_crawl_pages
Create Date: 2026-12-26

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0008_conversations"
down_revision: Union[str, None] = "0007_crawl_pages"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # bots carries a composite FK TO knowledge_bases but never had a
    # UNIQUE (id, tenant_id) of its own, so nothing could reference it that way.
    # conversations is the first table that needs to, and a composite FK requires
    # a unique constraint on exactly those columns.
    op.execute("ALTER TABLE bots ADD CONSTRAINT uq_bots_id_tenant UNIQUE (id, tenant_id);")

    op.execute(
        """
        CREATE TABLE conversations (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            bot_id uuid NOT NULL,
            channel text NOT NULL CHECK (channel IN ('playground', 'widget', 'api')),
            visitor_id text,
            started_at timestamptz NOT NULL DEFAULT now(),
            last_message_at timestamptz NOT NULL DEFAULT now(),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (bot_id, tenant_id) REFERENCES bots (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_conversations_tenant_id ON conversations (tenant_id);
        CREATE INDEX ix_conversations_bot_channel
            ON conversations (bot_id, channel, last_message_at DESC);
        CREATE TRIGGER trg_conversations_updated_at
            BEFORE UPDATE ON conversations
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    op.execute(
        """
        CREATE TABLE messages (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            conversation_id uuid NOT NULL,
            role text NOT NULL CHECK (role IN ('user', 'assistant')),
            content text NOT NULL,
            condensed_query text,
            answer_status text CHECK (
                answer_status IN ('answered', 'no_info', 'smalltalk', 'error', 'blocked')
            ),
            status_reason text,
            model text,
            prompt_version text,
            tokens_in int,
            tokens_out int,
            cost_inr numeric(12, 6),
            ttft_ms int,
            total_ms int,
            embed_ms int,
            retrieval_ms int,
            rerank_ms int,
            llm_ms int,
            embed_cache_hit boolean,
            langfuse_trace_id text,
            feedback text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (conversation_id, tenant_id)
                REFERENCES conversations (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_messages_tenant_id ON messages (tenant_id);
        CREATE INDEX ix_messages_conversation ON messages (conversation_id, created_at);
        CREATE TRIGGER trg_messages_updated_at
            BEFORE UPDATE ON messages
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    op.execute(
        """
        CREATE TABLE message_sources (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            message_id uuid NOT NULL,
            -- Plain uuids, no FK: deleting a document must never break the record
            -- of what the bot already said, which is why the title and url are
            -- snapshotted alongside.
            chunk_id uuid NOT NULL,
            document_id uuid,
            title_snapshot text,
            url_snapshot text,
            rank int NOT NULL,
            dense_score double precision,
            keyword_score double precision,
            rerank_score double precision,
            in_context boolean NOT NULL DEFAULT false,
            cited boolean NOT NULL DEFAULT false,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (message_id, tenant_id)
                REFERENCES messages (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_message_sources_tenant_id ON message_sources (tenant_id);
        CREATE INDEX ix_message_sources_message ON message_sources (message_id, rank);
        CREATE TRIGGER trg_message_sources_updated_at
            BEFORE UPDATE ON message_sources
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # The same protections as every other tenant-owned table. FORCE matters
    # because rag_owner owns these tables and would otherwise be exempt from the
    # policy it just created.
    for table in ("conversations", "messages", "message_sources"):
        op.execute(
            f"""
            ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
            ALTER TABLE {table} FORCE ROW LEVEL SECURITY;
            CREATE POLICY tenant_isolation ON {table}
                USING (tenant_id = app_current_tenant())
                WITH CHECK (tenant_id = app_current_tenant());
            GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO rag_app;
            """
        )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS message_sources;")
    op.execute("DROP TABLE IF EXISTS messages;")
    op.execute("DROP TABLE IF EXISTS conversations;")
    op.execute("ALTER TABLE bots DROP CONSTRAINT IF EXISTS uq_bots_id_tenant;")
