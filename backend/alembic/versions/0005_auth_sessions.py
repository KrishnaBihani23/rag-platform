"""0005_auth_sessions

Day 3 authentication: full_name on app_users, plus two GLOBAL (no tenant_id,
no RLS) tables.

Both tables store only the SHA-256 hash of their token, never the token itself -
the raw value exists only in the user's cookie / verification link. A database
dump therefore cannot be replayed as a login. They are global because a session
belongs to a user, not a tenant: the active tenant is a column on the session,
re-verified against memberships on every request (see app.modules.auth.deps).

Revision ID: 0005_auth_sessions
Revises: 0004_security_hardening
Create Date: 2026-12-24

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005_auth_sessions"
down_revision: Union[str, None] = "0004_security_hardening"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE app_users ADD COLUMN full_name text;")

    op.execute(
        """
        CREATE TABLE user_sessions (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL REFERENCES app_users (id) ON DELETE CASCADE,
            token_hash text NOT NULL UNIQUE,
            active_tenant_id uuid REFERENCES tenants (id) ON DELETE SET NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            last_seen_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL,
            ip text,
            user_agent text,
            revoked_at timestamptz
        );
        CREATE INDEX ix_user_sessions_user_id ON user_sessions (user_id);
        CREATE TRIGGER trg_user_sessions_updated_at
            BEFORE UPDATE ON user_sessions
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    op.execute(
        """
        CREATE TABLE email_verification_tokens (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL REFERENCES app_users (id) ON DELETE CASCADE,
            token_hash text NOT NULL UNIQUE,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL,
            used_at timestamptz
        );
        CREATE INDEX ix_email_verification_tokens_user_id ON email_verification_tokens (user_id);
        CREATE TRIGGER trg_email_verification_tokens_updated_at
            BEFORE UPDATE ON email_verification_tokens
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # rag_app reads/writes both tables; they predate no default privileges because
    # ALTER DEFAULT PRIVILEGES in the init script already covers tables created by
    # rag_owner, but being explicit here keeps the grant visible next to the DDL.
    op.execute(
        """
        GRANT SELECT, INSERT, UPDATE, DELETE ON user_sessions TO rag_app;
        GRANT SELECT, INSERT, UPDATE, DELETE ON email_verification_tokens TO rag_app;
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS email_verification_tokens;")
    op.execute("DROP TABLE IF EXISTS user_sessions;")
    op.execute("ALTER TABLE app_users DROP COLUMN IF EXISTS full_name;")
