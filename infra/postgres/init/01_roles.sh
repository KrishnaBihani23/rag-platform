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

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    -- Extensions required by the platform (pgvector for embeddings, pgcrypto for gen_random_uuid()).
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE EXTENSION IF NOT EXISTS pgcrypto;

    -- rag_owner: owns the schema/tables. Used ONLY by Alembic migrations, never at runtime.
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_owner') THEN
            CREATE ROLE rag_owner WITH LOGIN PASSWORD '${RAG_OWNER_PASSWORD}';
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

    -- Database + schema ownership/usage.
    GRANT CONNECT ON DATABASE "${POSTGRES_DB}" TO rag_owner, rag_app;
    ALTER SCHEMA public OWNER TO rag_owner;
    GRANT USAGE ON SCHEMA public TO rag_app;

    -- Tables/sequences that rag_owner creates in the future (via Alembic) automatically
    -- grant the right privileges to rag_app, so we never have to remember to GRANT by hand.
    ALTER DEFAULT PRIVILEGES FOR ROLE rag_owner IN SCHEMA public
        GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app;
    ALTER DEFAULT PRIVILEGES FOR ROLE rag_owner IN SCHEMA public
        GRANT USAGE, SELECT ON SEQUENCES TO rag_app;

    -- Anything that already exists (there is nothing yet on Day 1, but keep this safe/idempotent).
    GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO rag_app;
    GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO rag_app;
EOSQL
