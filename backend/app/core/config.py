"""Application configuration, loaded exclusively from environment variables.

Fails fast (at import time) with a clear error if a required variable is missing,
rather than letting the app start in a half-configured state.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property, lru_cache
from typing import Any, Final

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# chunks.embedding's pgvector width. Changing this is a breaking schema change for
# existing embeddings - it requires a new migration that adds a new vector column
# (or table) and bumps chunks.index_version, never an in-place ALTER of this one.
EMBEDDING_DIMENSIONS: Final[int] = 1536


class Settings(BaseSettings):
    """All runtime configuration for the API server and Celery workers."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: str = Field(default="development", alias="ENV")
    app_name: str = Field(default="rag-platform", alias="APP_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Required: no defaults. Missing values raise a validation error at startup.
    database_url: str = Field(alias="DATABASE_URL")
    migration_database_url: str = Field(alias="MIGRATION_DATABASE_URL")
    redis_url: str = Field(alias="REDIS_URL")

    cors_origins: str = Field(default="", alias="CORS_ORIGINS")

    # The dashboard's exact origin. Doubles as the CORS allowlist (credentialed)
    # and the only Origin accepted on state-changing requests (see app.core.csrf).
    dashboard_origin: str = Field(default="http://localhost:5173", alias="DASHBOARD_ORIGIN")

    # Secure cookies require HTTPS, which local dev does not have. Only ever set
    # this false for local development.
    session_cookie_secure: bool = Field(default=True, alias="SESSION_COOKIE_SECURE")

    # --- uploads -------------------------------------------------------------
    max_upload_mb: int = Field(default=20, alias="MAX_UPLOAD_MB")
    upload_dir: str = Field(default="/data/uploads", alias="UPLOAD_DIR")

    # --- embeddings ----------------------------------------------------------
    # litellm's "<provider>/<model>" form, e.g. openai/text-embedding-3-small.
    embedding_model: str = Field(default="openai/text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")
    # Any OpenAI-compatible base URL. Empty means the provider's own default.
    embedding_api_base: str = Field(default="", alias="EMBEDDING_API_BASE")
    # Must equal EMBEDDING_DIMENSIONS above, which is baked into chunks.embedding's
    # column width; validated at startup by app.modules.ingestion.embedding.
    embedding_dimension: int = Field(default=EMBEDDING_DIMENSIONS, alias="EMBEDDING_DIMENSION")
    # "litellm" (real provider) or "fake" (deterministic, offline). The real-worker
    # integration test sets this to "fake" so it never spends a key.
    embedder: str = Field(default="litellm", alias="EMBEDDER")
    # How many embedding batches may be in flight at once. Bounded because the
    # provider rate-limits: an unbounded fan-out earns a wall of 429s.
    embedding_concurrency: int = Field(default=4, ge=1, le=32, alias="EMBEDDING_CONCURRENCY")
    # Rupees per million embedding tokens, so an ingestion job and an eval run can
    # report what they actually cost. Previously only the chat model was priced,
    # which made every cost figure quietly incomplete.
    embedding_price_inr_per_1m: float = Field(default=0.0, alias="EMBEDDING_PRICE_INR_PER_1M")

    # --- chat model ----------------------------------------------------------
    # litellm's "<provider>/<model>" form.
    llm_model: str = Field(default="openai/gpt-4o-mini", alias="LLM_MODEL")
    # Both fall back to the EMBEDDING_* values when unset: the same provider
    # serves both in this deployment, and two copies of one key is one more place
    # to get it wrong.
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_api_base: str = Field(default="", alias="LLM_API_BASE")
    # Low, not zero: an institute chatbot should be consistent, but 0 makes some
    # models repeat themselves verbatim across turns.
    llm_temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=500, alias="LLM_MAX_TOKENS")
    llm_timeout_s: float = Field(default=60.0, alias="LLM_TIMEOUT_S")
    # Rupees per million tokens. 0 means "unknown", and cost_inr is then 0 rather
    # than a guess - a wrong number in a billing column is worse than no number.
    llm_price_input_inr_per_1m: float = Field(default=0.0, alias="LLM_PRICE_INPUT_INR_PER_1M")
    llm_price_output_inr_per_1m: float = Field(default=0.0, alias="LLM_PRICE_OUTPUT_INR_PER_1M")

    @property
    def effective_llm_api_key(self) -> str:
        return self.llm_api_key or self.embedding_api_key

    @property
    def effective_llm_api_base(self) -> str:
        return self.llm_api_base or self.embedding_api_base

    # --- retrieval and generation ---------------------------------------------
    retrieval_dense_k: int = Field(default=30, alias="RETRIEVAL_DENSE_K")
    retrieval_keyword_k: int = Field(default=30, alias="RETRIEVAL_KEYWORD_K")
    # Reciprocal Rank Fusion's damping constant. 60 is the value from the original
    # paper and is not worth tuning before there is an eval set to tune against.
    rrf_k: int = Field(default=60, alias="RRF_K")
    # "noop" (the default since day 14 measured the cross-encoder as not earning
    # its latency) or "onnx" / "cross-encoder" for the ONNX model, which is only
    # in the image when it was built with INCLUDE_RERANKER=true.
    reranker: str = Field(default="noop", alias="RERANKER")
    # How many of the fused candidates are actually rescored. The cross-encoder
    # costs ~38 ms per pair on CPU, so this is the single biggest latency knob in
    # the system: 30 pairs is ~1.1 s before the model is even called. Day 14
    # measures whether depth 30 buys anything over 20 or 15.
    rerank_depth: int = Field(default=30, ge=1, le=200, alias="RERANK_DEPTH")
    reranker_model: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL")
    # Below this rerank score nothing is considered relevant enough to answer
    # from, and the LLM is never called. See the calibration note in
    # app/modules/retrieval/rerank.py.
    rerank_min_score: float = Field(default=-4.0, alias="RERANK_MIN_SCORE")
    # The same gate, for when nothing rescored anything (RERANKER=noop, the
    # default). Dense cosine similarity, so the scale is fixed at -1..1 whatever
    # the query - which is exactly what RERANK_MIN_SCORE is not. 0.40 is the
    # midpoint of the empty band measured on the demo corpus: the lowest
    # answerable question scored 0.483 and the highest off-topic probe 0.333.
    # See scripts/calibrate_dense_gate.py, which produced those numbers and
    # which should be re-run against any new corpus or embedding model.
    # Zero or below disables the gate; the test suite does that, because
    # FakeEmbedder's similarities are hash noise and mean nothing.
    retrieval_min_dense_similarity: float = Field(
        default=0.40, ge=-1.0, le=1.0, alias="RETRIEVAL_MIN_DENSE_SIMILARITY"
    )
    # Below this, refuse for free: no model call, no tokens. Above it but below
    # the gate threshold is the SOFT zone, where the model is called and may
    # refuse by itself.
    #
    # Calibrated the same way the threshold was - highest off-topic similarity
    # plus a margin - and for the same corpus. A knowledge base that has been
    # calibrated carries its own value in pipeline_config.gate_hard_floor and
    # this is only the fallback. Zero or below disables the free refusal
    # entirely, which is a legitimate setting for an owner who would rather pay
    # four paise than ever refuse.
    retrieval_hard_floor: float = Field(default=0.28, ge=-1.0, le=1.0, alias="RETRIEVAL_HARD_FLOOR")
    # Whether a finished ingestion automatically recalibrates the knowledge base
    # it belongs to. On in production; off in the test suite, where a crawl test
    # would otherwise generate fifteen questions with the model and run a
    # retrieval for each - minutes of work, and a provider call in a test that has
    # no business making one. The "Recalibrate" button ignores this.
    calibration_auto_enabled: bool = Field(default=True, alias="CALIBRATION_AUTO_ENABLED")
    rag_context_k: int = Field(default=5, alias="RAG_CONTEXT_K")
    rag_max_context_tokens: int = Field(default=3000, alias="RAG_MAX_CONTEXT_TOKENS")
    # How many previous user/assistant turns are loaded as memory.
    rag_history_turns: int = Field(default=3, alias="RAG_HISTORY_TURNS")
    # Query embeddings are cached for a month: the text is a question, and the
    # model does not change under us without a config change.
    query_embedding_cache_ttl_s: int = Field(
        default=30 * 24 * 3600, alias="QUERY_EMBEDDING_CACHE_TTL_S"
    )
    llm_provider: str = Field(default="litellm", alias="LLM_PROVIDER")

    # --- observability (Langfuse) ---------------------------------------------
    langfuse_enabled: bool = Field(default=False, alias="LANGFUSE_ENABLED")
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    # Note the region: Langfuse Cloud projects live in one of several hosts and a
    # key from one returns 401 on another, with a message that blames the
    # credentials rather than the host.
    langfuse_host: str = Field(default="https://cloud.langfuse.com", alias="LANGFUSE_HOST")
    # Fraction of chats traced. Errors are traced regardless - see
    # app.core.observability.sampling.should_trace, which is the only place that
    # decision is made.
    langfuse_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0, alias="LANGFUSE_SAMPLE_RATE")
    # Whether question, context and answer text are sent at all. When true the
    # text still passes through the mask first; when false only ids, scores,
    # counts and timings leave the building.
    langfuse_capture_content: bool = Field(default=False, alias="LANGFUSE_CAPTURE_CONTENT")
    # Customers never get Langfuse access, so a trace link in the dashboard is a
    # dead end for them and an information leak about our tooling. Dev only.
    show_trace_links: bool = Field(default=False, alias="SHOW_TRACE_LINKS")

    @property
    def langfuse_active(self) -> bool:
        """Tracing is on AND has somewhere to send to.

        Checked in one place so that a half-configured environment degrades to
        "no tracing" rather than to an exception on the first chat.
        """
        return bool(self.langfuse_enabled and self.langfuse_public_key and self.langfuse_secret_key)

    # --- evaluation (day 13) ---------------------------------------------------
    # The judge must be stronger than the model being judged, or it rubber-stamps
    # its own failure modes. Kept separate from llm_model for exactly that reason.
    eval_judge_model: str = Field(default="openai/gpt-4o-mini", alias="EVAL_JUDGE_MODEL")
    eval_concurrency: int = Field(default=3, ge=1, le=16, alias="EVAL_CONCURRENCY")
    # Whether the judged metrics are computed. Turned off per run (through a
    # run's config_overrides) for the experiments that only need retrieval and
    # the deterministic checks: the judge is four model calls per item and the
    # dominant cost of a run, and a tuning sweep that changes retrieval does not
    # need it on every arm.
    eval_judge_enabled: bool = Field(default=True, alias="EVAL_JUDGE_ENABLED")

    # --- widget (days 15-17) ---------------------------------------------------
    # Where the widget's frame and assets are served from. The loader posts the
    # session token to exactly this origin and the iframe accepts messages from
    # nowhere else, so a wrong value here means a widget that silently never
    # starts rather than one that is insecure.
    widget_origin: str = Field(default="http://localhost:8000", alias="WIDGET_ORIGIN")
    # The API base the widget calls. Separate from widget_origin because in
    # production they are different hostnames (widget.<domain> and api.<domain>)
    # served by the same app.
    public_api_url: str = Field(default="http://localhost:8000", alias="PUBLIC_API_URL")
    # Signs the session tokens. assert_widget_secret refuses the published
    # default in production.
    widget_token_secret: str = Field(default="change-me-in-production", alias="WIDGET_TOKEN_SECRET")
    # Salts the hashed visitor IP stored on a lead. A rotation invalidates
    # nothing; it only means older rows cannot be correlated with newer ones,
    # which for an abuse signal is acceptable.
    widget_ip_salt: str = Field(default="rag-platform-widget", alias="WIDGET_IP_SALT")
    # Per-bot ceiling on messages per minute, over and above the per-visitor and
    # per-IP limits. A bot embedded on a busy site is the case this exists for.
    widget_bot_messages_per_minute: int = Field(
        default=120, ge=1, alias="WIDGET_BOT_MESSAGES_PER_MINUTE"
    )

    # --- crawler -------------------------------------------------------------
    # An honest User-Agent. A crawler that hides what it is cannot be blocked by a
    # site that does not want it, which is not a position we want to be in.
    crawler_user_agent: str = Field(
        default="RagPlatformBot/0.1 (+https://ragplatform.example/bot)",
        alias="CRAWLER_USER_AGENT",
    )
    # THE SSRF KILL SWITCH. False everywhere except a test environment that needs
    # to crawl a local test server. Enforced at startup: see assert_crawler_config.
    crawler_allow_private_hosts: bool = Field(default=False, alias="CRAWLER_ALLOW_PRIVATE_HOSTS")
    # Ports the crawler may connect to. A non-standard port is usually an internal
    # service, so the default is the two web ports and nothing else.
    # A NARROW exception to the SSRF guard: these exact hostnames may resolve to a
    # private address. Everything else - every other host, every Playwright
    # sub-request, every redirect to a different host - keeps the full rules.
    #
    # It exists because CRAWLER_ALLOW_PRIVATE_HOSTS is far too blunt for the one
    # thing it was being reached for: crawling the bundled demo site over the
    # compose network. That flag disables the guard for EVERY url a customer can
    # submit, which turns the crawler into an internal port scanner; this names
    # one host and leaves the guard standing everywhere else.
    #
    # Still refused in production by assert_crawler_config.
    crawler_private_host_allowlist: str = Field(default="", alias="CRAWLER_PRIVATE_HOST_ALLOWLIST")
    crawler_allowed_ports: str = Field(default="80,443", alias="CRAWLER_ALLOWED_PORTS")
    crawler_connect_timeout: float = Field(default=5.0, alias="CRAWLER_CONNECT_TIMEOUT")
    crawler_read_timeout: float = Field(default=15.0, alias="CRAWLER_READ_TIMEOUT")
    crawler_max_body_mb: int = Field(default=5, alias="CRAWLER_MAX_BODY_MB")
    # Depth 5 rather than 4: on a college site without a sitemap the fee table is
    # typically home -> academics -> department -> admissions -> fees, which is
    # already four hops, and anything linked from there was unreachable.
    crawler_max_depth: int = Field(default=5, alias="CRAWLER_MAX_DEPTH")
    crawler_max_redirects: int = Field(default=5, alias="CRAWLER_MAX_REDIRECTS")
    # Concurrent requests to ONE domain. Politeness, not throughput.
    crawler_per_domain_concurrency: int = Field(default=4, alias="CRAWLER_PER_DOMAIN_CONCURRENCY")
    # Floor on the gap between requests to one domain, whatever robots.txt says.
    crawler_min_delay_seconds: float = Field(default=0.5, alias="CRAWLER_MIN_DELAY_SECONDS")
    # Colleges put the answers people actually ask for - fee structure, intake,
    # the approval letter - in PDFs, and 20 was not enough to hold them: pict.edu
    # alone links more than that behind view.php.
    # Both spellings are accepted: CRAWLER_MAX_LINKED_FILES is what shipped and
    # is in deployed .env files, CRAWL_MAX_LINKED_FILES is the name the rest of
    # the crawl-budget settings use.
    crawler_max_linked_files: int = Field(
        default=40,
        validation_alias=AliasChoices("CRAWL_MAX_LINKED_FILES", "CRAWLER_MAX_LINKED_FILES"),
    )
    # Playwright is slow and heavy, so it is a fallback, not the default path.
    crawler_browser_enabled: bool = Field(default=True, alias="CRAWLER_BROWSER_ENABLED")
    # 12 s, down from 20 s. Measured: the browser fallback was most of a 7 s
    # median per page on a real college site, and a page that has not reached
    # DOMContentLoaded in 12 s is not going to produce text worth the wait.
    crawler_browser_timeout_ms: int = Field(default=12000, alias="CRAWLER_BROWSER_TIMEOUT_MS")
    # Below this many words, the HTTP fetch is assumed to be an empty SPA shell.
    crawler_browser_word_threshold: int = Field(default=200, alias="CRAWLER_BROWSER_WORD_THRESHOLD")
    # How long to wait for the network to go quiet AFTER DOMContentLoaded. A page
    # with polling or analytics never goes quiet, so this is a ceiling, not a
    # target.
    crawler_browser_idle_ms: int = Field(default=2000, alias="CRAWLER_BROWSER_IDLE_MS")
    # Consecutive browser failures on one domain before we stop trying for the
    # rest of that crawl. A site where Chromium times out once usually times out
    # every time, and three 12 s waits is the most that guess is worth.
    crawler_browser_failure_streak: int = Field(default=3, alias="CRAWLER_BROWSER_FAILURE_STREAK")
    # What the Add-website form offers. NOT the plan limit: the plan limit is a
    # ceiling, and defaulting to it meant a customer who wanted 30 pages started a
    # 500-page crawl.
    crawl_default_max_pages: int = Field(default=50, alias="CRAWL_DEFAULT_MAX_PAGES")
    # Fetched pages per incremental build batch. Small enough that the "Added"
    # counter moves visibly, large enough that boilerplate statistics and the
    # embedding call both have something to work with.
    crawl_build_batch_size: int = Field(default=10, alias="CRAWL_BUILD_BATCH_SIZE")
    # Pages used to compute the site-wide boilerplate fingerprint before the first
    # batch is built. Below this the "appears on more than half the pages" test is
    # noise.
    crawl_boilerplate_sample_pages: int = Field(default=15, alias="CRAWL_BOILERPLATE_SAMPLE_PAGES")

    @cached_property
    def crawler_allowed_ports_set(self) -> frozenset[int]:
        """Parses "80,443" and, for test environments, "1024-65535" ranges.

        Cached: validate_url consults it for every URL and every redirect hop, and
        a range expands to tens of thousands of integers.

        Ranges exist so the test suite can allow the ephemeral port its local
        server binds to, without weakening the production default.
        """
        ports: set[int] = set()
        for part in self.crawler_allowed_ports.split(","):
            item = part.strip()
            if not item:
                continue
            if "-" in item:
                low, _, high = item.partition("-")
                ports.update(range(int(low), int(high) + 1))
            else:
                ports.add(int(item))
        return frozenset(ports)

    @cached_property
    def crawler_private_hosts_set(self) -> frozenset[str]:
        """The allowlist, normalised the same way validate_url normalises a host:
        lower-cased and with any trailing dot removed, so "Demo-Site." and
        "demo-site" are the same entry."""
        return frozenset(
            host.strip().rstrip(".").lower()
            for host in self.crawler_private_host_allowlist.split(",")
            if host.strip()
        )

    @property
    def crawler_max_body_bytes(self) -> int:
        return self.crawler_max_body_mb * 1024 * 1024

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> list[str]:
        """CORS_ORIGINS as a parsed list, splitting the comma-separated env value."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


class UnsafeConfiguration(RuntimeError):
    """A configuration that would be dangerous in production."""


# Written by the Dockerfile when INCLUDE_RERANKER=true. Its absence means the
# 88 MB model is not in the image.
RERANKER_MARKER = "/opt/fastembed-cache/.reranker-present"

# The names that select the ONNX cross-encoder. Two spellings because the setting
# shipped as "cross-encoder" and the day 15 brief calls it "onnx"; refusing one of
# them would be a trap for no benefit.
ONNX_RERANKERS: Final[frozenset[str]] = frozenset({"onnx", "cross-encoder", "cross_encoder"})


def assert_reranker_config(settings: Settings) -> None:
    """Refuses to start with a reranker the image cannot serve.

    Without this the first question of a fresh process would try to download the
    model from huggingface.co - 88 MB on a visitor's first question, or an
    exception if the network is closed, whichever is worse. Failing at boot with
    a message that names the build arg is the kind of error someone can act on.
    """
    import os

    if settings.reranker.strip().lower() not in ONNX_RERANKERS:
        return
    if os.path.exists(RERANKER_MARKER):
        return
    raise UnsafeConfiguration(
        f"RERANKER={settings.reranker!r} needs the ONNX cross-encoder model, which "
        f"this image was not built with. Either set RERANKER=noop (the measured "
        f"default - see backend/eval/baseline.json), or rebuild with "
        f"--build-arg INCLUDE_RERANKER=true."
    )


def assert_crawler_config(settings: Settings) -> None:
    """Refuses to start with the SSRF guard disabled outside a test environment.

    CRAWLER_ALLOW_PRIVATE_HOSTS exists so the test suite can crawl a server on
    127.0.0.1. In production it would turn every customer-supplied URL into a
    request our own network will happily route - the cloud metadata endpoint
    included. A silent misconfiguration here is the difference between a crawler
    and an internal port scanner, so it fails loudly at boot rather than quietly
    at request time.
    """
    protected = settings.env.strip().lower() in {"production", "prod", "staging"}
    if not protected:
        return

    if settings.crawler_allow_private_hosts:
        raise UnsafeConfiguration(
            "CRAWLER_ALLOW_PRIVATE_HOSTS=true is not allowed when "
            f"ENV={settings.env!r}. It disables the SSRF guard and must only ever "
            "be set in a test environment."
        )

    # The narrow allowlist is narrower, but it is still a hole in the guard, and a
    # hostname that resolves privately in production is an internal service.
    if settings.crawler_private_hosts_set:
        raise UnsafeConfiguration(
            "CRAWLER_PRIVATE_HOST_ALLOWLIST is not allowed when "
            f"ENV={settings.env!r} (got "
            f"{sorted(settings.crawler_private_hosts_set)}). It lets named hosts "
            "resolve to private addresses and must only ever be set in "
            "development or test."
        )


@lru_cache
def _base_settings() -> Settings:
    """Cached Settings instance. pydantic-settings raises ValidationError (fail fast)
    if a required env var is missing, with a message naming the missing field(s).
    """
    return Settings()  # type: ignore[call-arg]


# An evaluation run needs to answer questions under a DIFFERENT configuration -
# rerank depth 15, say - without that leaking into the API process it shares with
# live traffic. A ContextVar is the only mechanism that gets this right: it is
# per-asyncio-task, so two eval runs with different overrides can be in flight at
# once, and it is copied into threads by asyncio.to_thread, so the reranker sees
# the same override as its caller. Mutating the cached Settings instead would
# silently reconfigure every concurrent chat.
_override: ContextVar[Settings | None] = ContextVar("settings_override", default=None)


def get_settings() -> Settings:
    """The active configuration: a run's override if one is set, else the base."""
    return _override.get() or _base_settings()


# Kept as an attribute of get_settings so that the thirty existing
# `get_settings.cache_clear()` calls in the test suite keep working. The cache
# moved to _base_settings when the override was introduced; the name callers use
# did not need to.
get_settings.cache_clear = _base_settings.cache_clear  # type: ignore[attr-defined]


@contextmanager
def settings_override(**values: Any) -> Iterator[Settings]:
    """Applies configuration changes for the duration of the block.

    Copies the base settings and replaces the named fields. Unknown field names
    raise rather than being ignored: a typo in an experiment's overrides would
    otherwise produce a run labelled "rerank depth 15" that silently used 30, and
    the resulting number would go into a baseline.
    """
    base = get_settings()
    unknown = set(values) - set(type(base).model_fields)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")

    # model_copy rather than a new Settings(): the override is expressed in field
    # names, not environment aliases, and must not re-read the environment.
    patched = base.model_copy(update=values)
    token = _override.set(patched)
    try:
        yield patched
    finally:
        _override.reset(token)
