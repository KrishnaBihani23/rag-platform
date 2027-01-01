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
from app.modules.retrieval.gate import GateDecision


@dataclass(frozen=True)
class RuntimeFacts:
    """The per-answer facts that are not settings.

    index_version belongs to the knowledge base, and keyword_fallback_used is
    decided by the query itself, so neither can be read from Settings.
    """

    index_version: int
    keyword_fallback_used: bool = False
    reranker_name: str | None = None
    # How the relevance gate decided, when it ran. None for the paths that never
    # reach it: smalltalk, and the failures that happen before retrieval.
    gate: GateDecision | None = None
    # The query that went to the embedder and the keyword arm, when it differs
    # from what the student typed - see retrieval/query_rewrite.py. Recorded
    # because a retrieval that found the wrong thing is unexplainable without the
    # text that was actually searched for.
    retrieval_query: str | None = None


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
        # Which score the gate measured, what it read and what it compared
        # against. Without these a refusal is unexplainable after the fact, and
        # a gate on the wrong scale looks identical to a gate that is working.
        "gate_metric": facts.gate.metric if facts.gate else None,
        "gate_value": facts.gate.value if facts.gate else None,
        "gate_threshold": facts.gate.threshold if facts.gate else None,
        "keyword_rescue": facts.gate.keyword_rescue if facts.gate else False,
        # refused / soft / pass. "The model was never called" and "the model was
        # called and refused by itself" produce the same answer text and need
        # completely different fixes.
        "gate_zone": facts.gate.zone if facts.gate else None,
        "gate_floor": facts.gate.floor if facts.gate else None,
        "retrieval_min_dense_similarity": cfg.retrieval_min_dense_similarity,
        "retrieval_hard_floor": cfg.retrieval_hard_floor,
        "retrieval_query": facts.retrieval_query,
    }
