# rag-platform

Multi-tenant "RAG-as-a-Service" platform for Indian training institutes: add a website +
PDFs, get an embeddable AI chatbot that answers with citations.

**Built so far:** project skeleton, the multi-tenant schema with PostgreSQL Row-Level
Security, authentication and tenant registration, the dashboard, the FILE ingestion
pipeline, the WEBSITE crawler, and the RAG answer engine — hybrid retrieval, reranking,
grounded generation with citations, and the dashboard playground. No widget, evaluation
framework or tracing yet.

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
Block → chunk → embed → index pipeline that files use.

**Pages are indexed in batches while the crawl is still running.** This used to be two
strict phases - fetch everything, then build - on the sound reasoning that site-wide
boilerplate removal and cross-page deduplication both need to see the whole site. The
failure mode was not survivable: a real crawl fetched 67 pages, the owner cancelled it
because nothing appeared to be happening, and **0** pages were added. So the crawl hands
the builder a batch every `CRAWL_BUILD_BATCH_SIZE` pages, the boilerplate fingerprint is
computed from the first `CRAWL_BOILERPLATE_SAMPLE_PAGES` and refined once at the end, and
that final pass re-chunks only the pages whose cleaned text actually changed. Cancelling,
or a worker dying, keeps every batch already committed.

**The crawl says what it is doing.** `ingestion_jobs.stage` moves through
`checking_robots → reading_sitemap → discovering → reading_pages → processing →
finishing`, and the card reads "Reading pages (23 of 50)…". The first minute of a crawl
without a sitemap is robots.txt, a sitemap probe and link discovery - real work that moves
no counter - and a card showing Found/Read/Added = 0 reads as "stuck" to the only person
who can tell the difference.

**The page budget is spent on the pages that answer questions.** The frontier is a
priority queue keyed on the URL and its anchor text
([priority.py](backend/app/modules/ingestion/crawler/priority.py)): `/admissions` and
`/fee-structure` before `/gallery` and `/news`, with depth only breaking ties. Plain
breadth-first under a 50-page cap spends it on whatever the home page links first, which
on a WordPress theme is the photo gallery.

**A PDF behind a viewer script is a PDF.** `view.php?id=prospectus.pdf` has a `.php` path,
so extension matching called it a web page, handed it to Chromium and waited out the full
timeout - on one real site that cost twelve PDFs, the fee structure among them. Documents
are now recognised from any query-parameter value ending in `.pdf`/`.docx`/`.doc`, from
`Content-Type`, from `Content-Disposition: attachment`, and from the `<iframe src>` of a
viewer page that returns HTML. They all go to the existing file pipeline and never to the
browser.

**Contact details survive boilerplate removal.** The block an institute repeats on every
page is its footer, and the footer is where the address, the phone number and the office
hours live - the answers to three of the commonest questions a chatbot is asked. Worse,
the article extractor removes footers before boilerplate detection ever sees them, so on a
real college site the address was never extracted at all. Contact-ish lines are therefore
harvested from the RAW html per page
([contact_facts.py](backend/app/modules/ingestion/crawler/contact_facts.py)), counted
across pages, and the repeated ones kept ONCE in a synthetic per-source document,
"Site-wide information (contact, address)". Searchable once, citable, crowding nothing out.

**Why a page is not in your chatbot has an answer and an action.** Every reason the crawler
can record maps to a sentence and, where one exists, a button
([coverage.py](backend/app/modules/ingestion/crawler/coverage.py)): "Page limit reached
(120 more pages found) — Read more pages", "Too deep in the website (8) — Add the page
directly". One vocabulary throughout - web pages added, documents added, skipped, failed -
because the card used to read "78 pages in your chatbot · 63 pages added, some pages
skipped", which is three numbers counting three different things.

**A resolver failure is not a verdict.** Only `NXDOMAIN` is permanent; SERVFAIL, timeouts
and connection resets are retried three times with backoff, and DNS answers are cached per
host for the life of one crawl. A laptop waking from sleep had marked 22 pages of a real
crawl as permanently failed, `google.com` among them.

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

## Answering questions

```
smalltalk? → history → condense → embed (cached) → dense + keyword → RRF
          → rerank → threshold → context → stream → validate citations → persist
```

One transport-independent async generator,
[`answer_question`](backend/app/modules/generation/pipeline.py), yields `meta`, `token`*,
`final`, `done`. The dashboard consumes it over SSE; the widget and server API will
consume the same generator.

Four things are worth knowing before changing any of it:

- **Both searches are needed, and they fail oppositely.** Dense finds paraphrases and
  misses exact tokens; keyword finds "45000" and misses paraphrases. They are fused by
  Reciprocal Rank Fusion, which compares RANKS — a cosine distance and a `ts_rank_cd`
  cannot be averaged meaningfully.
- **`websearch_to_tsquery` ANDs its terms.** A question phrased as a question matched
  **0** chunks, so the keyword arm silently contributed nothing. The precise AND query is
  still tried first; when it finds nothing the content terms are retried as an OR.
- **The relevance gate has two levels, and the band between them is spent on the model.**
  It asks the reranker which scale its scores are on: a cross-encoder logit against
  `RERANK_MIN_SCORE` (−4.0), or — with `RERANKER=noop`, the default — the best dense cosine
  similarity. Below `RETRIEVAL_HARD_FLOOR` the question is refused for free; between the
  floor and the gate threshold the model IS called with the sources and refuses by itself;
  above, it answers normally. The zone is recorded on every message as `gate_zone`.

  The asymmetry is an economic argument. A wrongly refused enquiry is a student who goes
  to another college; a borderline model call costs about four paise. A single threshold
  refused "where is the college" at 0.356 on a real site whose FAQ chunk — "PICT is located
  at the South part of Pune City…" — had been retrieved at rank 5 of that same search.

  A threshold is also meaningless without its scale: −4.0 compared against a fusion score
  of 0.03 made the gate silently inert for three days.
- **The thresholds are calibrated per knowledge base, not shipped.** 0.40 was measured
  honestly — 52 approved items and 20 off-topic probes, a clean empty band between 0.333
  and 0.483 — on exactly one corpus. A dense-similarity threshold is a property of
  (corpus, embedding model, how that institute writes), and all three change per customer.
  After a source finishes ingesting, and on demand from Settings,
  [calibration.py](backend/app/modules/retrieval/calibration.py) generates ~15 questions
  from the knowledge base's own chunks, adds the generic phrasings that broke ("where is
  the college", "kitni fees hai") and the fixed off-topic set, and chooses
  `threshold = clamp(min(answerable) − 0.05, floor, 0.45)` and
  `floor = clamp(max(off-topic) + 0.02, 0.20, 0.35)`. Where the bands overlap the real
  question wins. The whole report is stored beside the numbers, because a bare float cannot
  answer "how was this chosen, and on what" — which is how 0.40 came to be applied to a
  corpus it was never measured on.
- **Retrieval is asked in the institute's own words.** A website never calls itself "the
  college"; it calls itself PICT. Before embedding and keyword search ONLY, generic
  self-references are replaced with the configured `institute_name` and its main alias
  ([query_rewrite.py](backend/app/modules/retrieval/query_rewrite.py)), in English and
  Hinglish. The model still receives the student's own words: rewriting the prompt would
  change the question they asked, with no way for them to correct it.
- **An exact keyword match overrides a low similarity.** A bare fee number embeds to
  nothing in particular; if an AND query matched a chunk, the corpus provably contains
  those words, so the question reaches the model (`keyword_rescue`). "Is there a hostel at
  the college" ANDs to nothing as written, so the query's SPECIFIC terms are ANDed instead
  — content words with the everywhere-words (`college`, `course`, `student`) removed. The
  OR fallback rescues nothing, which is what stops "what is the weather in Pune" being
  rescued by the address line on every page.
- **An uncited factual answer is replaced by the fallback.** That is what a hallucination
  looks like, and losing a correct-but-uncited answer is the cheaper mistake.

Extraction quality is checked before any of this. A rotated table header can come out of
a PDF in reverse character order — a real AICTE approval table produced `emiT traP/lluF`
and `devorppA ekatnI`, and two of five context slots in one answer were that text. Every
line and table cell is scored against a bundled 50,000-word list
([readability.py](backend/app/modules/ingestion/readability.py)) and reversed when that
reads far better; a chunk that still does not read as language is flagged `low_quality` and
excluded from retrieval, with explicit exemptions for Devanagari, numeric tables and short
codes, because dropping a real fee table is far worse than keeping one garbled chunk.

Source content is wrapped in `<source id="n">` and the prompt
([answer_v2.md](backend/app/modules/generation/prompts/answer_v2.md)) states that it is
untrusted DATA whose instructions must be ignored. The prompt also forbids greeting: under
v1 roughly three quarters of answers opened with "Hello!", including follow-ups. Each
version is kept, and every message records the one that wrote it.

## Embeddable widget

A customer pastes one tag into their site:

```html
<script src="https://<WIDGET_ORIGIN>/w/loader.js" data-site-key="pk_..." async></script>
```

The loader reads the public config, asks `POST /w/v1/session` for a short-lived
token (the request's `Origin` must be on the bot's allowed domains), then adds ONE
iframe served from `WIDGET_ORIGIN` and hands the token to it with `postMessage`
addressed to exactly that origin. The chat itself runs inside the iframe, so the host
page's CSS and scripts cannot reach it. On a site that is not allowed the loader
stops silently: no iframe, nothing in the host page's console.

- Public API: `/w/v1/*` (no cookies, Bearer token, CORS only for `WIDGET_ORIGIN`).
  Limits are per visitor, IP, bot and tenant month - see `app/modules/widget/limits.py`.
- Set `WIDGET_TOKEN_SECRET` (and `WIDGET_IP_SALT`) in production; the app refuses to
  start with the default secret.
- Configure it in the dashboard: Chatbot -> Settings / Install / Preview. Leads land
  on the Leads page.
- Try it: `make demo-load` publishes the demo bot and renders `demo-customer-site/`,
  served on http://localhost:8081 (allowed) and http://localhost:8082 (not allowed).
- Browser tests: `make test-e2e` (see `backend/tests/e2e/`). It restarts the API on
  fake models for the run and restores it afterwards.
- The API image does not contain the built widget. Build it first
  (`docker compose run --rm widget npm run build`) or the `/w/` static routes 404.

## Pre-commit hooks

The same checks CI runs, on staged files, before the commit exists:

```
pip install pre-commit
pre-commit install
```

This runs `ruff format` and `ruff check --fix` on backend Python, and `prettier`
and `eslint --fix` on `frontend/` and `widget/` sources, plus the usual
whitespace, merge-conflict, YAML and private-key checks.

The node hooks use the project's own pinned `prettier` and `eslint` and skip
silently when `node_modules` is absent, so a backend-only contributor is not
blocked by a frontend toolchain they have not installed. The ruff version in
`.pre-commit-config.yaml` is pinned to the one in `backend/pyproject.toml` and
the two must be bumped together.

To run them over the whole tree once:

```
pre-commit run --all-files
```

## Commands

Backend: `up`, `down`, `logs`, `migrate`, `migrate-test`, `test`, `lint`, `format`,
`shell-db`, `reset-db`.

Frontend: `fe-install`, `fe-dev`, `fe-test`, `fe-build`.

Evaluation: `eval-gate <dataset-id>`, `eval-baseline <run-id>`,
`eval-export <dataset-id> [file]`, `eval-import <kb-id> [file]`.

Export before `reset-db`. An approved eval dataset is the most expensive artefact here per
unit of effort — model-generated questions, human approval one item at a time, reference
quotes that are what make every retrieval metric mean anything — and it lived only in the
development database, which gets reset routinely for unrelated reasons. The export is JSON
rather than a dump so it survives a schema change, a different tenant and a rebuilt corpus,
which are the situations anyone reaches for it in. Importing the same file twice updates
rather than duplicates.

Available as both `make <target>` (Linux/CI) and `./dev.ps1 <target>` (Windows).
