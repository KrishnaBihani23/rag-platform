# rag-platform

Multi-tenant "RAG-as-a-Service" platform for Indian training institutes: add a website +
PDFs, get an embeddable AI chatbot that answers with citations.

**This is the Day 1 skeleton only** — project structure, config, health checks, DB roles,
Celery wiring, and CI. No auth, no tables, no RAG, no frontend yet.

## Architecture

- Modular monolith: one FastAPI codebase, two process types (API server, Celery worker).
- PostgreSQL 17 + pgvector, Redis 7, Celery, Docker Compose.
- Multi-tenancy via PostgreSQL Row-Level Security (Day 2). Today, only the DB roles
  (`rag_owner`, `rag_app`) that RLS will depend on are prepared.

## Quick start

```bash
cp .env.example .env   # edit passwords as needed
make up                 # builds and starts postgres, redis, api, worker
make migrate             # runs `alembic upgrade head` (baseline, no-op)
curl http://localhost:8000/api/v1/health/ready
```

## Repository layout

```
backend/      FastAPI app + Celery workers (see backend/app)
frontend/     placeholder - tenant dashboard (not built yet)
widget/       placeholder - embeddable chat widget (not built yet)
infra/        Postgres init scripts (roles, extensions)
```

## Database roles

- `rag_owner` — owns the schema/tables, used only by Alembic migrations.
- `rag_app` — runtime role for the API and workers. `NOSUPERUSER`, `NOBYPASSRLS`, so Day 2's
  RLS policies will actually apply to it.

See [infra/postgres/init/01_roles.sh](infra/postgres/init/01_roles.sh) for how these are
created from environment variables on first Postgres start.

## Makefile targets

`up`, `down`, `logs`, `migrate`, `test`, `lint`, `format`, `shell-db`, `reset-db`.
