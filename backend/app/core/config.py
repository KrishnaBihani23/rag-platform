"""Application configuration, loaded exclusively from environment variables.

Fails fast (at import time) with a clear error if a required variable is missing,
rather than letting the app start in a half-configured state.
"""

from __future__ import annotations

from functools import cached_property, lru_cache
from typing import Final

from pydantic import Field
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
    reranker: str = Field(default="cross-encoder", alias="RERANKER")
    reranker_model: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL")
    # Below this rerank score nothing is considered relevant enough to answer
    # from, and the LLM is never called. See the calibration note in
    # app/modules/retrieval/rerank.py.
    rerank_min_score: float = Field(default=-4.0, alias="RERANK_MIN_SCORE")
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
    crawler_allowed_ports: str = Field(default="80,443", alias="CRAWLER_ALLOWED_PORTS")
    crawler_connect_timeout: float = Field(default=5.0, alias="CRAWLER_CONNECT_TIMEOUT")
    crawler_read_timeout: float = Field(default=15.0, alias="CRAWLER_READ_TIMEOUT")
    crawler_max_body_mb: int = Field(default=5, alias="CRAWLER_MAX_BODY_MB")
    crawler_max_depth: int = Field(default=4, alias="CRAWLER_MAX_DEPTH")
    crawler_max_redirects: int = Field(default=5, alias="CRAWLER_MAX_REDIRECTS")
    # Concurrent requests to ONE domain. Politeness, not throughput.
    crawler_per_domain_concurrency: int = Field(default=3, alias="CRAWLER_PER_DOMAIN_CONCURRENCY")
    # Floor on the gap between requests to one domain, whatever robots.txt says.
    crawler_min_delay_seconds: float = Field(default=0.5, alias="CRAWLER_MIN_DELAY_SECONDS")
    crawler_max_linked_files: int = Field(default=20, alias="CRAWLER_MAX_LINKED_FILES")
    # Playwright is slow and heavy, so it is a fallback, not the default path.
    crawler_browser_enabled: bool = Field(default=True, alias="CRAWLER_BROWSER_ENABLED")
    crawler_browser_timeout_ms: int = Field(default=20000, alias="CRAWLER_BROWSER_TIMEOUT_MS")
    # Below this many words, the HTTP fetch is assumed to be an empty SPA shell.
    crawler_browser_word_threshold: int = Field(default=200, alias="CRAWLER_BROWSER_WORD_THRESHOLD")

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


def assert_crawler_config(settings: Settings) -> None:
    """Refuses to start with the SSRF guard disabled outside a test environment.

    CRAWLER_ALLOW_PRIVATE_HOSTS exists so the test suite can crawl a server on
    127.0.0.1. In production it would turn every customer-supplied URL into a
    request our own network will happily route - the cloud metadata endpoint
    included. A silent misconfiguration here is the difference between a crawler
    and an internal port scanner, so it fails loudly at boot rather than quietly
    at request time.
    """
    if settings.crawler_allow_private_hosts and settings.env.strip().lower() in {
        "production",
        "prod",
        "staging",
    }:
        raise UnsafeConfiguration(
            "CRAWLER_ALLOW_PRIVATE_HOSTS=true is not allowed when "
            f"ENV={settings.env!r}. It disables the SSRF guard and must only ever "
            "be set in a test environment."
        )


@lru_cache
def get_settings() -> Settings:
    """Cached Settings instance. pydantic-settings raises ValidationError (fail fast)
    if a required env var is missing, with a message naming the missing field(s).
    """
    return Settings()  # type: ignore[call-arg]
