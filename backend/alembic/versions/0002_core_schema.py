"""0002_core_schema

Day 2: core multi-tenant tables (no RLS yet - see 0003_rls_policies).

Conventions applied to every table (per project convention, layered on top of the
per-table columns below): uuid PK default gen_random_uuid(), created_at/updated_at
timestamptz default now() with updated_at maintained by a trigger, status/type
columns as text + CHECK (not Postgres ENUM, for easier migrations), tenant_id uuid
NOT NULL + btree index on every tenant-owned table. Cross-tenant reference
protection: parent tables carry UNIQUE (id, tenant_id); children reference them via
composite FK (child.parent_id, child.tenant_id) -> parent(id, tenant_id), so a row
in tenant A can never point to a row in tenant B at the database level.

plans and app_users are the two GLOBAL tables (no tenant_id): a plan is shared
catalog data, and a user can belong to many tenants via memberships.

Revision ID: 0002_core_schema
Revises: 0001_baseline
Create Date: 2026-12-24

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

from app.core.config import EMBEDDING_DIMENSIONS

# revision identifiers, used by Alembic.
revision: str = "0002_core_schema"
down_revision: Union[str, None] = "0001_baseline"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        CREATE FUNCTION set_updated_at() RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            NEW.updated_at = now();
            RETURN NEW;
        END;
        $$;
        """
    )

    # --- plans (GLOBAL, no tenant_id) -----------------------------------------
    op.execute(
        """
        CREATE TABLE plans (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            code text NOT NULL UNIQUE,
            name text NOT NULL,
            limits jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TRIGGER trg_plans_updated_at
            BEFORE UPDATE ON plans
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )
    op.execute(
        """
        INSERT INTO plans (code, name, limits)
        VALUES (
            'pilot',
            'Pilot',
            '{"max_pages": 500, "max_documents": 1000, "max_messages_per_month": 2000, "max_bots": 3}'::jsonb
        )
        ON CONFLICT (code) DO NOTHING;
        """
    )

    # --- app_users (GLOBAL, no tenant_id) -------------------------------------
    op.execute(
        """
        CREATE TABLE app_users (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            email text NOT NULL,
            password_hash text,
            email_verified_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE UNIQUE INDEX ux_app_users_email_lower ON app_users (lower(email));
        CREATE TRIGGER trg_app_users_updated_at
            BEFORE UPDATE ON app_users
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- tenants ---------------------------------------------------------------
    # Special case: tenants IS the tenant root, so it has no tenant_id column of
    # its own - its id plays that role for every other table's tenant_id FK.
    op.execute(
        """
        CREATE TABLE tenants (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            name text NOT NULL,
            slug text NOT NULL UNIQUE,
            vertical text NOT NULL DEFAULT 'education',
            status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended')),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TRIGGER trg_tenants_updated_at
            BEFORE UPDATE ON tenants
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- memberships -------------------------------------------------------
    op.execute(
        """
        CREATE TABLE memberships (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            user_id uuid NOT NULL REFERENCES app_users (id),
            role text NOT NULL CHECK (role IN ('owner', 'admin', 'viewer')),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (tenant_id, user_id)
        );
        CREATE INDEX ix_memberships_tenant_id ON memberships (tenant_id);
        CREATE INDEX ix_memberships_user_id ON memberships (user_id);
        CREATE TRIGGER trg_memberships_updated_at
            BEFORE UPDATE ON memberships
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- subscriptions -----------------------------------------------------
    # UNIQUE (tenant_id) below also serves as the required btree index on tenant_id.
    op.execute(
        """
        CREATE TABLE subscriptions (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL UNIQUE REFERENCES tenants (id),
            plan_id uuid NOT NULL REFERENCES plans (id),
            status text NOT NULL CHECK (status IN ('trial', 'active', 'past_due', 'cancelled')),
            current_period_start timestamptz,
            current_period_end timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TRIGGER trg_subscriptions_updated_at
            BEFORE UPDATE ON subscriptions
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- knowledge_bases -----------------------------------------------------
    # UNIQUE (id, tenant_id): referenced by composite FK from bots/sources/documents/chunks.
    op.execute(
        """
        CREATE TABLE knowledge_bases (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            name text NOT NULL,
            active_index_version int NOT NULL DEFAULT 1,
            pipeline_config jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id)
        );
        CREATE INDEX ix_knowledge_bases_tenant_id ON knowledge_bases (tenant_id);
        CREATE TRIGGER trg_knowledge_bases_updated_at
            BEFORE UPDATE ON knowledge_bases
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- bots ------------------------------------------------------------------
    op.execute(
        """
        CREATE TABLE bots (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            kb_id uuid NOT NULL,
            name text NOT NULL,
            site_key text NOT NULL UNIQUE,
            allowed_domains text[] NOT NULL DEFAULT '{}',
            config jsonb NOT NULL DEFAULT '{}'::jsonb,
            status text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'live', 'disabled')),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            FOREIGN KEY (kb_id, tenant_id) REFERENCES knowledge_bases (id, tenant_id)
        );
        CREATE INDEX ix_bots_tenant_id ON bots (tenant_id);
        CREATE TRIGGER trg_bots_updated_at
            BEFORE UPDATE ON bots
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- sources -----------------------------------------------------------
    # UNIQUE (id, tenant_id): referenced by composite FK from ingestion_jobs/documents.
    op.execute(
        """
        CREATE TABLE sources (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            kb_id uuid NOT NULL,
            type text NOT NULL CHECK (type IN ('website', 'file')),
            url text,
            crawl_config jsonb,
            status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
            last_synced_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (kb_id, tenant_id) REFERENCES knowledge_bases (id, tenant_id)
        );
        CREATE INDEX ix_sources_tenant_id ON sources (tenant_id);
        CREATE TRIGGER trg_sources_updated_at
            BEFORE UPDATE ON sources
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- ingestion_jobs ------------------------------------------------------
    op.execute(
        """
        CREATE TABLE ingestion_jobs (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            source_id uuid NOT NULL,
            type text NOT NULL CHECK (type IN ('crawl', 'upload', 'resync', 'reindex')),
            status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'succeeded', 'partial', 'failed')),
            stats jsonb,
            error text,
            started_at timestamptz,
            finished_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            FOREIGN KEY (source_id, tenant_id) REFERENCES sources (id, tenant_id)
        );
        CREATE INDEX ix_ingestion_jobs_tenant_id ON ingestion_jobs (tenant_id);
        CREATE TRIGGER trg_ingestion_jobs_updated_at
            BEFORE UPDATE ON ingestion_jobs
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- documents -----------------------------------------------------------
    # UNIQUE (id, tenant_id): referenced by composite FK from chunks.
    op.execute(
        """
        CREATE TABLE documents (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            kb_id uuid NOT NULL,
            source_id uuid NOT NULL,
            url text,
            canonical_url text,
            filename text,
            title text,
            content_hash text,
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'indexed', 'failed', 'deleted')),
            version int NOT NULL DEFAULT 1,
            deleted_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (kb_id, tenant_id) REFERENCES knowledge_bases (id, tenant_id),
            FOREIGN KEY (source_id, tenant_id) REFERENCES sources (id, tenant_id)
        );
        CREATE UNIQUE INDEX ux_documents_kb_content_hash
            ON documents (kb_id, content_hash)
            WHERE deleted_at IS NULL;
        CREATE INDEX ix_documents_tenant_id ON documents (tenant_id);
        CREATE TRIGGER trg_documents_updated_at
            BEFORE UPDATE ON documents
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    # --- chunks ----------------------------------------------------------------
    # embedding width comes from app.core.config.EMBEDDING_DIMENSIONS (currently 1536).
    # Changing that constant does NOT retroactively resize this column - bumping it
    # requires a new migration (new column/table) plus a new chunks.index_version.
    op.execute(
        f"""
        CREATE TABLE chunks (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants (id),
            kb_id uuid NOT NULL,
            document_id uuid NOT NULL,
            ordinal int NOT NULL,
            heading_path text,
            text text NOT NULL,
            token_count int,
            embedding vector({EMBEDDING_DIMENSIONS}),
            tsv tsvector GENERATED ALWAYS AS (
                to_tsvector('simple', coalesce(heading_path, '') || ' ' || text)
            ) STORED,
            metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
            flags text[] NOT NULL DEFAULT '{{}}',
            index_version int,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            FOREIGN KEY (kb_id, tenant_id) REFERENCES knowledge_bases (id, tenant_id),
            FOREIGN KEY (document_id, tenant_id) REFERENCES documents (id, tenant_id) ON DELETE CASCADE
        );
        CREATE INDEX ix_chunks_tsv ON chunks USING gin (tsv);
        CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
        CREATE INDEX ix_chunks_tenant_kb_indexver ON chunks (tenant_id, kb_id, index_version);
        CREATE TRIGGER trg_chunks_updated_at
            BEFORE UPDATE ON chunks
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS chunks;")
    op.execute("DROP TABLE IF EXISTS documents;")
    op.execute("DROP TABLE IF EXISTS ingestion_jobs;")
    op.execute("DROP TABLE IF EXISTS sources;")
    op.execute("DROP TABLE IF EXISTS bots;")
    op.execute("DROP TABLE IF EXISTS knowledge_bases;")
    op.execute("DROP TABLE IF EXISTS subscriptions;")
    op.execute("DROP TABLE IF EXISTS memberships;")
    op.execute("DROP TABLE IF EXISTS tenants;")
    op.execute("DROP TABLE IF EXISTS app_users;")
    op.execute("DROP TABLE IF EXISTS plans;")
    op.execute("DROP FUNCTION IF EXISTS set_updated_at();")
