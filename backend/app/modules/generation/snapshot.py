"""The configuration that produced one answer.

Stored on every assistant message and sent to Langfuse as trace metadata, for one
reason: days 13 and 14 exist to change these values, and an answer recorded under
the old values cannot be compared with one recorded under the new values unless
each says which it was.

Deliberately a flat dict of primitives. It is written to jsonb, shipped to a
tracing backend, embedded in eval run configs and diffed between runs - anything
nested or typed makes all four of those harder for no benefit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.modules.generation.prompt import PROMPT_VERSION


@dataclass(frozen=True)
class RuntimeFacts:
    """The per-answer facts that are not settings.

    index_version belongs to the knowledge base, and keyword_fallback_used is
    decided by the query itself, so neither can be read from Settings.
    """

    index_version: int
    keyword_fallback_used: bool = False
    reranker_name: str | None = None


def config_snapshot(facts: RuntimeFacts, settings: Settings | None = None) -> dict[str, Any]:
    """The knobs behind one answer, as a flat jsonb-ready dict."""
    cfg = settings or get_settings()
    return {
        "reranker": cfg.reranker,
        "reranker_model": facts.reranker_name or cfg.reranker_model,
        "rerank_depth": cfg.rerank_depth,
        "rerank_min_score": cfg.rerank_min_score,
        "rag_context_k": cfg.rag_context_k,
        "rag_max_context_tokens": cfg.rag_max_context_tokens,
        "retrieval_dense_k": cfg.retrieval_dense_k,
        "retrieval_keyword_k": cfg.retrieval_keyword_k,
        "rrf_k": cfg.rrf_k,
        "llm_model": cfg.llm_model,
        "llm_temperature": cfg.llm_temperature,
        "llm_max_tokens": cfg.llm_max_tokens,
        "embedding_model": cfg.embedding_model,
        "prompt_version": PROMPT_VERSION,
        "index_version": facts.index_version,
        "keyword_fallback_used": facts.keyword_fallback_used,
    }
