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
    -- BYPASSRLS: rag_owner itself never queries tenant tables directly (DDL only),
    -- but Day 2's resolve_site_key() SECURITY DEFINER function runs as this role,
    -- and bots has FORCE ROW LEVEL SECURITY - which applies even to the table
    -- owner - so without BYPASSRLS that function could never see any bot, for any
    -- site_key. This grant cannot be made later from a migration: altering a
    -- role's own attributes requires CREATEROLE, which rag_owner deliberately
    -- does not have. rag_app (the only role the app/worker ever connect as) stays
    -- NOBYPASSRLS, so tenant isolation for every actual request is unaffected.
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_owner') THEN
            CREATE ROLE rag_owner WITH LOGIN BYPASSRLS PASSWORD '${RAG_OWNER_PASSWORD}';
        END IF;
    END
    \$\$;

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
