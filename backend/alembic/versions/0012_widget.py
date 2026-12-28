"""0012_widget

Days 15-17: the public embeddable widget.

`leads` is the point of the whole product for an institute - a chatbot that
answers questions but never captures an enquiry is a cost centre. It stores the
exact consent text that was on screen, not a reference to it: consent is a claim
about what a person was shown at a moment in time, and a settings change six
months later must not retroactively rewrite what they agreed to. The IP is
hashed rather than stored, because it is only ever needed to spot abuse, never
to identify anybody.

`widget_session_events` backs the "Check installation" indicator. One row per
origin per hour, not per session: the question it answers is "is the snippet
live on www.theirsite.com?", and that needs a last-seen timestamp, not a log of
every visitor.

`messages.feedback_comment` and `feedback_at` complete the thumbs-up/down that
day 8 left a bare column for.

Revision ID: 0012_widget
Revises: 0011_document_enabled
Create Date: 2026-12-28

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0012_widget"
down_revision: Union[str, None] = "0011_document_enabled"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = ("leads", "widget_session_events")


def upgrade() -> None:
    # --- feedback ------------------------------------------------------
    op.execute(
        """
        ALTER TABLE messages
            ADD COLUMN feedback_comment text,
            ADD COLUMN feedback_at timestamptz;

        ALTER TABLE messages DROP CONSTRAINT IF EXISTS messages_feedback_check;
        ALTER TABLE messages ADD CONSTRAINT messages_feedback_check
            CHECK (feedback IS NULL OR feedback IN ('up', 'down'));
        """
    )

    # --- leads ---------------------------------------------------------
    op.execute(
        """
        CREATE TABLE leads (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            bot_id uuid NOT NULL,
            -- Nullable, and NO foreign key: a lead is the thing of value here and
            -- must outlive the conversation it came from, including a conversation
            -- deleted for retention.
            conversation_id uuid,
            name text NOT NULL,
            phone text NOT NULL,
            email text,
            course_interest text,
            page_url text,
            -- The exact words that were on screen. Not a reference to a settings
            -- row, which could be edited afterwards.
            consent_text text NOT NULL,
            consent_at timestamptz NOT NULL DEFAULT now(),
            -- Hashed, never raw: needed to spot abuse, never to identify anyone.
            ip_hash text,
            user_agent text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (bot_id, tenant_id) REFERENCES bots (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_leads_tenant_id ON leads (tenant_id);
        CREATE INDEX ix_leads_bot_created ON leads (bot_id, created_at DESC);
        CREATE TRIGGER trg_leads_updated_at
            BEFORE UPDATE ON leads
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- install check ---------------------------------------------------
    op.execute(
        """
        CREATE TABLE widget_session_events (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            bot_id uuid NOT NULL,
            origin text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (bot_id, tenant_id) REFERENCES bots (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_widget_session_events_tenant_id ON widget_session_events (tenant_id);
        CREATE INDEX ix_widget_session_events_lookup
            ON widget_session_events (bot_id, origin, created_at DESC);
        CREATE TRIGGER trg_widget_session_events_updated_at
            BEFORE UPDATE ON widget_session_events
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
        ALTER TABLE messages DROP CONSTRAINT IF EXISTS messages_feedback_check;
        ALTER TABLE messages
            DROP COLUMN IF EXISTS feedback_at,
            DROP COLUMN IF EXISTS feedback_comment;
        """
    )
