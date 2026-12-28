"""0010_evaluation

Day 13: the evaluation framework's own tables.

Four tables, all tenant-owned with RLS enabled and forced, because an eval
dataset is a description of a customer's own knowledge base - the questions name
their courses and the reference answers quote their fees - and an eval result
contains the answers their bot gave. None of that is less sensitive than the
conversations it is derived from.

eval_results.retrieved holds the top 30 chunk ids with their fused and reranked
ranks and scores. It is jsonb rather than a child table on purpose: it is written
once, read whole, and never queried by chunk, and 30 rows per item per run would
otherwise be the largest table in the schema within a week of tuning.

ref_document_id is a plain uuid with NO foreign key, like message_sources: a
dataset must survive the deletion of the document it was generated from, or
re-indexing would silently destroy the baseline it is measured against.

'eval' joins the channel options on conversations, but eval runs pass
persist=False and write no conversations at all. The value exists so that a
future interactive eval - one where a human asks the questions - has somewhere to
live, and so that the constraint does not have to change then.

Revision ID: 0010_evaluation
Revises: 0009_message_observability
Create Date: 2026-12-27

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0010_evaluation"
down_revision: Union[str, None] = "0009_message_observability"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = ("eval_datasets", "eval_items", "eval_runs", "eval_results")


def upgrade() -> None:
    # knowledge_bases is referenced compositely below and, like bots before it,
    # never had a UNIQUE (id, tenant_id) of its own.
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'uq_knowledge_bases_id_tenant'
            ) THEN
                ALTER TABLE knowledge_bases
                    ADD CONSTRAINT uq_knowledge_bases_id_tenant UNIQUE (id, tenant_id);
            END IF;
        END $$;
        """
    )

    op.execute(
        """
        ALTER TABLE conversations DROP CONSTRAINT IF EXISTS conversations_channel_check;
        ALTER TABLE conversations ADD CONSTRAINT conversations_channel_check
            CHECK (channel IN ('playground', 'widget', 'api', 'eval'));
        """
    )

    op.execute(
        """
        CREATE TABLE eval_datasets (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            kb_id uuid NOT NULL,
            name text NOT NULL,
            origin text NOT NULL CHECK (origin IN ('generated', 'manual', 'mixed')),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (kb_id, tenant_id)
                REFERENCES knowledge_bases (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_eval_datasets_tenant_id ON eval_datasets (tenant_id);
        CREATE INDEX ix_eval_datasets_kb ON eval_datasets (kb_id, created_at DESC);
        CREATE TRIGGER trg_eval_datasets_updated_at
            BEFORE UPDATE ON eval_datasets
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    op.execute(
        """
        CREATE TABLE eval_items (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            dataset_id uuid NOT NULL,
            question text NOT NULL,
            reference_answer text,
            kind text NOT NULL CHECK (kind IN ('answerable', 'unanswerable')),
            language text NOT NULL CHECK (language IN ('en', 'hinglish', 'hi')),
            -- No FK, deliberately: re-indexing or deleting the source document
            -- must not destroy the baseline the dataset exists to measure.
            ref_document_id uuid,
            -- An EXACT span from the chunk that supports the reference answer.
            -- Ground truth is matched by containment of this text, never by
            -- chunk id, so that re-chunking does not invalidate the dataset.
            ref_quote text,
            approved boolean NOT NULL DEFAULT false,
            origin text NOT NULL CHECK (origin IN ('generated', 'manual')),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (dataset_id, tenant_id)
                REFERENCES eval_datasets (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_eval_items_tenant_id ON eval_items (tenant_id);
        CREATE INDEX ix_eval_items_dataset ON eval_items (dataset_id, kind, approved);
        CREATE TRIGGER trg_eval_items_updated_at
            BEFORE UPDATE ON eval_items
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    op.execute(
        """
        CREATE TABLE eval_runs (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            dataset_id uuid NOT NULL,
            label text NOT NULL,
            -- The full config snapshot including any overrides, so a run's
            -- numbers can always be attributed to a configuration.
            config jsonb NOT NULL DEFAULT '{}'::jsonb,
            git_sha text,
            status text NOT NULL
                CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
            metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
            cost_inr numeric(12, 6) NOT NULL DEFAULT 0,
            started_at timestamptz,
            finished_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (dataset_id, tenant_id)
                REFERENCES eval_datasets (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_eval_runs_tenant_id ON eval_runs (tenant_id);
        CREATE INDEX ix_eval_runs_dataset ON eval_runs (dataset_id, created_at DESC);
        CREATE TRIGGER trg_eval_runs_updated_at
            BEFORE UPDATE ON eval_runs
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    op.execute(
        """
        CREATE TABLE eval_results (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            run_id uuid NOT NULL,
            item_id uuid NOT NULL,
            answer text,
            answer_status text,
            -- Top 30 chunk ids with fused rank, reranked rank and both scores.
            retrieved jsonb NOT NULL DEFAULT '[]'::jsonb,
            -- 1-based position of the first relevant chunk in each list, or NULL
            -- when it never appeared. NULL and "not found" are the same thing
            -- here and both mean "no hit at any k".
            hit_rank_fused int,
            hit_rank_reranked int,
            metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
            first_token_ms int,
            total_ms int,
            tokens_in int,
            tokens_out int,
            cost_inr numeric(12, 6) NOT NULL DEFAULT 0,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            UNIQUE (run_id, item_id),
            FOREIGN KEY (run_id, tenant_id)
                REFERENCES eval_runs (id, tenant_id) ON DELETE CASCADE,
            FOREIGN KEY (item_id, tenant_id)
                REFERENCES eval_items (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_eval_results_tenant_id ON eval_results (tenant_id);
        CREATE INDEX ix_eval_results_run ON eval_results (run_id);
        CREATE TRIGGER trg_eval_results_updated_at
            BEFORE UPDATE ON eval_results
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    for table in _TABLES:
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
    for table in reversed(_TABLES):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE;")
    op.execute(
        """
        ALTER TABLE conversations DROP CONSTRAINT IF EXISTS conversations_channel_check;
        ALTER TABLE conversations ADD CONSTRAINT conversations_channel_check
            CHECK (channel IN ('playground', 'widget', 'api'));
        """
    )
