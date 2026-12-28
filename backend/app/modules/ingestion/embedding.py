"""Embedding, behind an interface that retrieval will reuse.

Query and document embeddings MUST come from the same model, so both live here
rather than being re-implemented on the retrieval side later - a mismatch there
would not raise an error, it would quietly return nonsense results, which is the
worst kind of bug to have in a search system.

Two implementations:

  * LiteLLMEmbedder - the real one. Any OpenAI-compatible provider, chosen by
    EMBEDDING_MODEL/EMBEDDING_API_BASE.
  * FakeEmbedder - deterministic and offline, for tests. Not a mock: it returns
    real, correctly shaped, normalised vectors derived from a hash of the text, so
    the same text always embeds the same way and nearest-neighbour queries behave
    sensibly without a network call.

Retries distinguish WHAT can be retried. A 429 or a 503 is the provider asking us
to wait; a 401 or a 400 will fail identically forever and retrying it just delays
telling the user something is misconfigured.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Final

import httpx
import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import EMBEDDING_DIMENSIONS, get_settings

logger = structlog.get_logger(__name__)

# litellm otherwise downloads model_prices_and_context_window.json from GitHub the
# first time it is used, which measured at ~21s of cold start and makes every
# worker depend on GitHub being reachable. The package ships the same file; this
# tells litellm to use it. Set before litellm is imported anywhere - it is read at
# import time, not per call.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

# The provider is asked for this many texts at a time. Large enough that a big
# document is a handful of calls, small enough to stay inside request size limits
# and to lose little work when one batch fails.
EMBED_BATCH_SIZE: Final[int] = 64
EMBED_TIMEOUT_SECONDS: Final[float] = 60.0
MAX_EMBED_ATTEMPTS: Final[int] = 4

# How many batches may be in flight at once. Bounded, not unlimited: the provider
# rate-limits, and an unbounded fan-out on a 2,000-chunk document would earn a
# wall of 429s that the retry logic then has to dig out of.
_CONNECTION_POOL_HEADROOM: Final[int] = 4

_client_lock = threading.Lock()
_shared_client: httpx.Client | None = None


def pool_limits() -> httpx.Limits:
    """The connection-pool configuration, exposed so it can be asserted on.

    httpx does not expose the limits of a constructed Client, and reaching into
    its private transport would be a test that breaks on an httpx upgrade without
    anything actually being wrong.
    """
    concurrency = get_settings().embedding_concurrency
    return httpx.Limits(
        # Enough connections for every concurrent batch, plus headroom.
        max_connections=concurrency + _CONNECTION_POOL_HEADROOM,
        max_keepalive_connections=concurrency + _CONNECTION_POOL_HEADROOM,
        keepalive_expiry=120.0,
    )


def shared_http_client() -> httpx.Client:
    """One pooled HTTP client for the whole process.

    litellm caches its provider clients internally, so connections were already
    being reused (measured: zero new TCP connects after the first call). This makes
    that a property of OUR code rather than of litellm's cache, which is keyed on
    call parameters and could change between versions - see
    test_embedding_client.py, which fails if a connection is ever reopened.
    """
    global _shared_client
    with _client_lock:
        if _shared_client is None:
            _shared_client = httpx.Client(
                timeout=httpx.Timeout(EMBED_TIMEOUT_SECONDS, connect=10.0),
                limits=pool_limits(),
            )
        return _shared_client


def reset_shared_http_client() -> None:
    """Closes the pooled client. For tests, and for a forked worker child that must
    not inherit its parent's sockets."""
    global _shared_client
    with _client_lock:
        if _shared_client is not None:
            _shared_client.close()
            _shared_client = None


class EmbeddingError(Exception):
    """Permanent embedding failure: bad credentials, bad request, wrong shape.

    Deliberately distinct from TransientEmbeddingError so the Celery task can tell
    "try again in a minute" from "this will never work".
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class TransientEmbeddingError(Exception):
    """Rate limit, timeout or server error: worth retrying."""


class Embedder(ABC):
    """Turns text into vectors. The contract retrieval will depend on."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embeds many texts, returning one vector per text IN ORDER.

        Order is part of the contract: callers zip the result back onto their
        chunks positionally.
        """

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embeds a single search query."""

    def _validate(self, vectors: list[list[float]], expected: int) -> list[list[float]]:
        """Checks count and width before anything reaches the database.

        A vector of the wrong width would be rejected by Postgres anyway, but with
        an opaque error from deep inside the insert. Failing here says which model
        and which dimension, which is what someone debugging actually needs.
        """
        if len(vectors) != expected:
            raise EmbeddingError(
                "embedding_count_mismatch",
                f"Expected {expected} embeddings, got {len(vectors)}.",
            )
        for index, vector in enumerate(vectors):
            if len(vector) != self.dimension:
                raise EmbeddingError(
                    "embedding_dimension_mismatch",
                    f"Model {self.model_name!r} returned a {len(vector)}-dimension vector "
                    f"at position {index}; this index stores {self.dimension} dimensions.",
                )
        return vectors


def _classify_provider_error(exc: Exception) -> Exception:
    """Maps a provider exception onto transient vs permanent.

    Matched on status code where litellm exposes one, and on the exception's class
    name otherwise - litellm wraps many provider SDKs and the concrete types vary
    by provider, so the name is the most portable signal available.
    """
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    name = type(exc).__name__

    if isinstance(status, int):
        if status == 429 or status >= 500:
            return TransientEmbeddingError(f"{name} (HTTP {status}): {exc}")
        if status in (401, 403):
            return EmbeddingError(
                "embedding_auth_failed",
                "The embedding service rejected our credentials. Please check the "
                "EMBEDDING_API_KEY configuration.",
            )
        if 400 <= status < 500:
            return EmbeddingError("embedding_request_rejected", f"{name} (HTTP {status}): {exc}")

    if any(
        hint in name
        for hint in (
            "Timeout",
            "RateLimit",
            "ServiceUnavailable",
            "InternalServer",
            "APIConnection",
            "Overloaded",
        )
    ):
        return TransientEmbeddingError(f"{name}: {exc}")

    if any(hint in name for hint in ("Authentication", "PermissionDenied")):
        return EmbeddingError(
            "embedding_auth_failed",
            "The embedding service rejected our credentials. Please check the "
            "EMBEDDING_API_KEY configuration.",
        )

    return EmbeddingError("embedding_failed", f"{name}: {exc}")


class LiteLLMEmbedder(Embedder):
    """The real embedder, via litellm.

    The API key is read from settings (i.e. the environment) at construction and
    passed per call. It is never logged, never put in an exception message and
    never stored on a document or job.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        dimension: int | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.embedding_model
        self._api_key = api_key if api_key is not None else settings.embedding_api_key
        self._api_base = api_base if api_base is not None else settings.embedding_api_base
        self._dimension = dimension or settings.embedding_dimension

        if self._dimension != EMBEDDING_DIMENSIONS:
            raise EmbeddingError(
                "embedding_dimension_misconfigured",
                f"EMBEDDING_DIMENSION is {self._dimension} but chunks.embedding stores "
                f"{EMBEDDING_DIMENSIONS}. These must match; changing the stored width "
                "needs a migration and a new index_version.",
            )
        if not self._api_key:
            raise EmbeddingError(
                "embedding_api_key_missing",
                "No EMBEDDING_API_KEY is configured, so documents cannot be indexed.",
            )

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    def _call(self, texts: list[str]) -> list[list[float]]:
        import litellm

        # litellm's own HTTP handler uses this session when set, so the pool is
        # ours rather than incidental.
        litellm.client_session = shared_http_client()

        kwargs: dict[str, Any] = {
            "model": self._model,
            "input": texts,
            "api_key": self._api_key,
            "timeout": EMBED_TIMEOUT_SECONDS,
        }
        # Only sent when configured: passing api_base=None makes litellm skip the
        # provider's own default routing for some providers.
        if self._api_base:
            kwargs["api_base"] = self._api_base

        try:
            response = litellm.embedding(**kwargs)
        except Exception as exc:  # noqa: BLE001 - translated immediately below
            raise _classify_provider_error(exc) from exc

        try:
            data = response["data"] if isinstance(response, dict) else response.data
            return [list(item["embedding"]) for item in data]
        except (KeyError, TypeError, AttributeError) as exc:
            raise EmbeddingError(
                "embedding_response_malformed",
                "The embedding service returned a response we could not read.",
            ) from exc

    @retry(
        retry=retry_if_exception_type(TransientEmbeddingError),
        stop=stop_after_attempt(MAX_EMBED_ATTEMPTS),
        # 1s, 2s, 4s: long enough for a rate-limit window to roll over, short
        # enough that a job does not hang for minutes.
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _call_with_retries(self, texts: list[str]) -> list[list[float]]:
        return self._call(texts)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embeds every text, in batches, up to `embedding_concurrency` at a time.

        ORDER IS PART OF THE CONTRACT: callers zip the result back onto their
        chunks positionally, so a reordered result would silently attach the wrong
        vector to the wrong chunk - a bug that produces no error and ruins every
        answer. Results are therefore written back into a pre-sized slot per batch,
        never appended as they complete.

        Retry behaviour is unchanged and per batch: one slow batch being retried
        does not hold up the others, and a permanently failing batch fails the
        whole call, as before.
        """
        if not texts:
            return []

        batches = [
            texts[start : start + EMBED_BATCH_SIZE]
            for start in range(0, len(texts), EMBED_BATCH_SIZE)
        ]
        concurrency = max(1, min(get_settings().embedding_concurrency, len(batches)))

        logger.info(
            "embedding_started",
            model=self._model,
            texts=len(texts),
            batches=len(batches),
            concurrency=concurrency,
        )

        if concurrency == 1 or len(batches) == 1:
            results = [self._call_with_retries(batch) for batch in batches]
        else:
            # One slot per batch, filled by index. ThreadPoolExecutor.map would also
            # preserve order, but this keeps the per-batch failure boundary obvious.
            results = [[] for _ in batches]
            with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="embed") as pool:
                futures = {
                    pool.submit(self._call_with_retries, batch): index
                    for index, batch in enumerate(batches)
                }
                for future in futures:
                    # .result() re-raises inside this thread, so a permanent error
                    # still propagates to the caller unchanged.
                    results[futures[future]] = future.result()

        vectors = [vector for batch_result in results for vector in batch_result]
        return self._validate(vectors, len(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._validate(self._call_with_retries([text]), 1)[0]

    def warm_up(self) -> None:
        """Opens the TLS connection and loads litellm's own lazy state.

        Called once per worker process so the first real document does not pay for
        it. Failures are logged and swallowed: a warm-up is an optimisation, and a
        provider that is down at boot must not stop the worker from starting.
        """
        try:
            self.embed_query("warm up")
        except Exception as exc:  # noqa: BLE001 - optimisation only
            logger.warning("embedder_warm_up_failed", error=str(exc))


class FakeEmbedder(Embedder):
    """Deterministic, offline, correctly shaped vectors.

    Derived from SHA-256 of the text, expanded to `dimension` floats and L2
    normalised, so cosine distance behaves: identical text gives distance 0 and
    different text gives something sensibly non-zero. Tests can therefore exercise
    the whole pipeline, including the vector column and the HNSW index, without a
    network call or a paid key.
    """

    def __init__(
        self, dimension: int | None = None, model_name: str = "fake/deterministic"
    ) -> None:
        self._dimension = dimension or EMBEDDING_DIMENSIONS
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vector(self, text: str) -> list[float]:
        # Enough hash material for `dimension` floats: one float per 2 bytes.
        needed = self._dimension * 2
        material = bytearray()
        counter = 0
        while len(material) < needed:
            material += hashlib.sha256(f"{counter}:{text}".encode()).digest()
            counter += 1

        raw = [
            int.from_bytes(material[i * 2 : i * 2 + 2], "big") / 65535.0 - 0.5
            for i in range(self._dimension)
        ]
        norm = math.sqrt(sum(value * value for value in raw)) or 1.0
        return [value / norm for value in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._validate([self._vector(text) for text in texts], len(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def get_embedder() -> Embedder:
    """The configured embedder.

    EMBEDDER=fake selects the offline one. The real-worker integration test sets
    it so that a genuine end-to-end run costs nothing and needs no key.
    """
    settings = get_settings()
    if settings.embedder.strip().lower() == "fake":
        return FakeEmbedder(dimension=settings.embedding_dimension)
    return LiteLLMEmbedder()


def embedding_cost_inr(tokens: int) -> float:
    """Rupees for `tokens` embedding tokens, from the configured price.

    Returns exactly 0.0 when EMBEDDING_PRICE_INR_PER_1M is unset, rather than
    guessing - a wrong number in a cost column is worse than a visible zero. Kept
    here rather than in the pipeline because ingestion and evaluation both need
    it and two copies of a price calculation drift.
    """
    price = get_settings().embedding_price_inr_per_1m
    if not price or tokens <= 0:
        return 0.0
    return round(tokens * price / 1_000_000, 6)
