"""Query embedding cache.

An institute chatbot gets the same questions over and over - "what are the fees",
"is there placement" - and embedding one costs a network round trip measured in
hundreds of milliseconds, on the critical path before retrieval even starts. The
text is a question and the model does not change under us without a config
change, so it caches well.

Keyed by tenant as well as model: the vectors would be identical across tenants,
but a shared key is a cross-tenant channel (one tenant could learn which questions
another's visitors ask by timing cache hits), and the saving is not worth that.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from uuid import UUID

import structlog

from app.core import redis as redis_module
from app.core.config import get_settings

logger = structlog.get_logger(__name__)

_WHITESPACE = re.compile(r"\s+")


def normalise_query(query: str) -> str:
    """Lowercased, trimmed, whitespace-collapsed.

    "  What  are the FEES? " and "what are the fees?" are one question, and
    treating them as two halves the hit rate for no benefit.
    """
    return _WHITESPACE.sub(" ", query.strip().lower())


def cache_key(tenant_id: UUID, model: str, query: str) -> str:
    digest = hashlib.sha256(normalise_query(query).encode("utf-8")).hexdigest()
    return f"qemb:{tenant_id}:{model}:{digest}"


@dataclass(frozen=True)
class CachedEmbedding:
    vector: list[float]
    hit: bool


async def get_cached_query_embedding(tenant_id: UUID, model: str, query: str) -> list[float] | None:
    """The cached vector, or None. A cache fault is never fatal."""
    try:
        raw = await redis_module.redis_client.get(cache_key(tenant_id, model, query))
    except Exception as exc:  # noqa: BLE001 - a cache miss is the safe fallback
        logger.warning("query_embedding_cache_read_failed", error=str(exc))
        return None
    if raw is None:
        return None
    try:
        vector = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(vector, list) or not vector:
        return None
    return [float(value) for value in vector]


async def store_query_embedding(
    tenant_id: UUID, model: str, query: str, vector: list[float]
) -> None:
    settings = get_settings()
    try:
        await redis_module.redis_client.setex(
            cache_key(tenant_id, model, query),
            settings.query_embedding_cache_ttl_s,
            json.dumps(vector),
        )
    except Exception as exc:  # noqa: BLE001 - caching is an optimisation
        logger.warning("query_embedding_cache_write_failed", error=str(exc))
