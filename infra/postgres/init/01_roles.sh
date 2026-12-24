#!/usr/bin/env bash
# Runs once, on first Postgres container start, via docker-entrypoint-initdb.d.
#
# Why a shell script instead of plain .sql:
# Postgres's init-db mechanism executes *.sql files with `psql` but does not expand
# shell/environment variables inside them. To keep passwords out of the image and out
# of version control, we generate the SQL here (a bash heredoc) and pipe it into psql,
# substituting ${RAG_OWNER_PASSWORD} / ${RAG_APP_PASSWORD} from the environment that
# docker-compose injects into the postgres container. The resulting SQL is never
# written to disk, only piped directly to psql's stdin.
set -euo pipefail

: "${RAG_OWNER_PASSWORD:?RAG_OWNER_PASSWORD must be set}"
: "${RAG_APP_PASSWORD:?RAG_APP_PASSWORD must be set}"
: "${POSTGRES_DB:?POSTGRES_DB must be set}"

# Roles are cluster-wide (not per-database), so they're created once here regardless
# of how many databases end up initialized below.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    -- rag_owner: owns the schema/tables. Used ONLY by Alembic migrations, never at runtime.
    -- Deliberately NOBYPASSRLS: it owns every tenant table, and those tables have
    -- FORCE ROW LEVEL SECURITY, so even the owner is subject to the policies. The
    -- one read path that must see across tenants (resolve_site_key) runs as
    -- rag_resolver instead - see below.
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_owner') THEN
            CREATE ROLE rag_owner WITH LOGIN NOBYPASSRLS PASSWORD '${RAG_OWNER_PASSWORD}';
        END IF;
    END
    \$\$;
    -- Idempotent for clusters created before this role attribute was corrected.
    ALTER ROLE rag_owner NOBYPASSRLS;

    -- rag_resolver: owns ONLY the resolve_site_key() SECURITY DEFINER function, so
    -- the public widget can turn a site_key into a tenant_id before any tenant
    -- context exists. NOLOGIN (nothing ever connects as it) and NOBYPASSRLS - it
    -- still goes through RLS, and reaches bots solely via the narrow
    -- bots_site_key_resolver SELECT policy plus a column-level grant on 4 columns
    -- (see migration 0004_security_hardening). Granting it TO rag_owner lets the
    -- migration transfer function ownership to it.
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_resolver') THEN
            CREATE ROLE rag_resolver WITH NOLOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
        END IF;
    END
    \$\$;
    GRANT rag_resolver TO rag_owner;

    -- rag_app: runtime role used by the API and Celery workers.
    -- NOSUPERUSER + NOBYPASSRLS is essential: Day 2's Row-Level Security policies must
    -- actually apply to this role, which they would not if it could bypass RLS.
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app') THEN
            CREATE ROLE rag_app WITH LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE PASSWORD '${RAG_APP_PASSWORD}';
        END IF;
    END
    \$\$;
EOSQL

# The test database (e.g. rag_test) isn't created automatically by the postgres image
# (only POSTGRES_DB is), so create it explicitly here if configured.
if [ -n "${POSTGRES_TEST_DB:-}" ]; then
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<-EOSQL
        SELECT 'CREATE DATABASE "${POSTGRES_TEST_DB}"'
        WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '${POSTGRES_TEST_DB}')
        \gexec
EOSQL
fi

# Applies extensions, schema ownership and default privileges to one database.
# Idempotent so it's safe to run on every container (re)start.
init_db() {
    local dbname="$1"
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$dbname" <<-EOSQL
        -- Extensions required by the platform (pgvector for embeddings, pgcrypto for gen_random_uuid()).
        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE EXTENSION IF NOT EXISTS pgcrypto;

        -- Database + schema ownership/usage.
        GRANT CONNECT ON DATABASE "${dbname}" TO rag_owner, rag_app;
        ALTER SCHEMA public OWNER TO rag_owner;
        GRANT USAGE ON SCHEMA public TO rag_app;

        -- Tables/sequences that rag_owner creates in the future (via Alembic) automatically
        -- grant the right privileges to rag_app, so we never have to remember to GRANT by hand.
        ALTER DEFAULT PRIVILEGES FOR ROLE rag_owner IN SCHEMA public
            GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app;
        ALTER DEFAULT PRIVILEGES FOR ROLE rag_owner IN SCHEMA public
            GRANT USAGE, SELECT ON SEQUENCES TO rag_app;

        -- Anything that already exists (nothing on a fresh database, but keep this safe/idempotent).
        GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO rag_app;
        GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO rag_app;
EOSQL
}

init_db "$POSTGRES_DB"
if [ -n "${POSTGRES_TEST_DB:-}" ]; then
    init_db "$POSTGRES_TEST_DB"
fi
