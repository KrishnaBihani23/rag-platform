# rag-platform

Multi-tenant "RAG-as-a-Service" platform for Indian training institutes: add a website +
PDFs, get an embeddable AI chatbot that answers with citations.

**Built so far:** project skeleton, the multi-tenant schema with PostgreSQL Row-Level
Security, authentication and tenant registration, the dashboard shell, the FILE ingestion
pipeline (upload → extract → chunk → embed → index), and the WEBSITE crawler feeding the
same pipeline. No retrieval, answering or widget code yet.

## Architecture

- Modular monolith: one FastAPI codebase, two process types (API server, Celery worker).
- PostgreSQL 17 + pgvector, Redis 7, Celery, Docker Compose.
- Vite + React dashboard, served in development behind a `/api` proxy so the browser
  sees a single origin.
- Multi-tenancy via PostgreSQL Row-Level Security: every tenant-owned table has
  `ENABLE` + `FORCE ROW LEVEL SECURITY` and a `tenant_id = app_current_tenant()` policy.
  The tenant context is set per transaction from the server-side session, never from a
  header, query param or request body.

## Quick start

```bash
cp .env.example .env    # edit passwords as needed
make up                 # postgres, redis, api, worker
make migrate            # alembic upgrade head
make fe-dev             # Vite dev server on :5173
```

Then open http://localhost:5173 and sign up. In development, the verification email is
logged instead of sent — find the link with:

```bash
docker compose logs api | grep verification_url
```

## Repository layout

```
backend/      FastAPI app + Celery workers (see backend/app)
frontend/     Vite + React dashboard (see frontend/README.md)
widget/       placeholder - embeddable chat widget (not built yet)
infra/        Postgres init scripts (roles, databases, extensions)
```

## Database roles

- `rag_owner` — owns the schema/tables, used only by Alembic migrations. `NOBYPASSRLS`:
  it owns the tables, but `FORCE ROW LEVEL SECURITY` means the policies apply to it too.
- `rag_app` — runtime role for the API and workers. `NOSUPERUSER`, `NOBYPASSRLS`, so the
  RLS policies actually apply to every request.
- `rag_resolver` — `NOLOGIN`, owns only `resolve_site_key()`. The public chat widget has
  to resolve a site key to a tenant before any session exists; this role is the single
  narrow path that can read across tenants, limited to a column-level `SELECT` on four
  columns of `bots` plus one `SELECT`-only policy.

See [infra/postgres/init/01_roles.sh](infra/postgres/init/01_roles.sh) for how these are
created on first Postgres start.

## Authentication

Opaque server-side sessions, not JWT: instant revocation and a server-controlled active
tenant. The `rs_session` cookie holds 256 bits of randomness; `user_sessions` stores only
its SHA-256 hash. Passwords are argon2id. State-changing requests must carry the
`DASHBOARD_ORIGIN` as their `Origin`, and failed logins are rate limited in Redis.

## File ingestion

Upload a PDF, Word, text, Markdown or CSV file and it becomes retrievable chunks:

```
upload → extract → normalise → chunk → embed → index
```

Three things are worth knowing before changing any of it:

- **One intermediate format.** Every extractor returns the same `ExtractedDocument` of
  `Block`s (heading / paragraph / list / table). The chunker never sees a file, which is
  why the website crawler will be one more extractor and nothing else.
  See [backend/app/modules/ingestion/types.py](backend/app/modules/ingestion/types.py).
- **The extension is a claim.** The real type comes from the file's magic bytes, so an
  `.exe` renamed to `.pdf` is rejected. The uploaded filename is stored as data and never
  used to build a path.
- **Chunks never cross a heading**, and each carries its heading path
  (`Courses > Full Stack Java > Fees`). A fee under one course must never land in the same
  chunk as another's.

Embeddings go through any OpenAI-compatible provider (`EMBEDDING_MODEL`,
`EMBEDDING_API_BASE`). Set `EMBEDDER=fake` for a deterministic offline embedder — that is
what the tests and CI use, so neither ever needs a key.

## Website crawling

Add a website and its pages become retrievable chunks through the same
Block → chunk → embed → index pipeline that files use. Two phases: fetch every page,
then - once the whole site is known - remove site-wide boilerplate, collapse duplicates
and index what is left.

**All network access goes through one module.**
[safe_fetch.py](backend/app/modules/ingestion/crawler/safe_fetch.py) is the only place
the crawler may touch the network, because a URL typed by a customer is a server-side
request forgery waiting to happen. It resolves DNS itself and rejects every private,
loopback, link-local, reserved and carrier-grade-NAT address (v4 and v6, including
IPv4-mapped and numeric forms like `http://2130706433`), then PINS the connection to the
address it validated so a second DNS answer cannot redirect it. Redirects are followed by
hand, re-validating each hop. Chromium gets the same treatment through a route handler,
because it has its own network stack and a page's JavaScript must not be able to read the
cloud metadata endpoint.

`CRAWLER_ALLOW_PRIVATE_HOSTS` exists only so the test suite can crawl `127.0.0.1`. The
app **refuses to start** with it enabled when `ENV` is production or staging.

Crawls run on their own Celery queue, served by `worker-crawl` - the only image with a
browser - so a long crawl never delays another tenant's file upload.

## Commands

Backend: `up`, `down`, `logs`, `migrate`, `migrate-test`, `test`, `lint`, `format`,
`shell-db`, `reset-db`.

Frontend: `fe-install`, `fe-dev`, `fe-test`, `fe-build`.

Available as both `make <target>` (Linux/CI) and `./dev.ps1 <target>` (Windows).
