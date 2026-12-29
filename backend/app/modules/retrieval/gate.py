"""The relevance gate: does the knowledge base plausibly contain an answer?

This runs BEFORE the model is called, and it is the only thing standing between
"who won the IPL?" and a paid generation. Getting it wrong in either direction is
expensive: too strict and a real question is refused, too loose and every
stranger's idle question costs money.

WHY THIS MODULE EXISTS AT ALL. The gate used to be one line comparing the best
rerank score with RERANK_MIN_SCORE (-4.0). That threshold was calibrated for the
ONNX cross-encoder, whose scores are unbounded logits. Day 14 then made
RERANKER=noop the default - and NoopReranker sets rerank_score to the RRF fusion
score, which is at most about 0.03. A threshold of -4.0 against a maximum of 0.03
can never trigger, so from day 14 until this change the gate was silently inert
and every off-topic question reached the model.

The lesson is not "pick a better number". It is that a threshold is meaningless
without knowing which scale it is on, so the gate now ASKS the reranker what its
scores mean (`Reranker.score_scale`) and picks the matching metric:

  logit  (a real cross-encoder scored the pairs) -> gate on the rerank score.
  fusion (nothing rescored anything)             -> gate on dense similarity.

Dense cosine similarity is the right fallback because it is the only score in the
system on a fixed, comparable scale: -1 to 1, same meaning for every query.

KEYWORD RESCUE. Dense retrieval is bad at exact tokens - a bare "45000" or a
course name embeds to nothing in particular. So if the PRIMARY keyword query (the
precise AND form, not the OR fallback) matched at least one chunk, the gate does
not refuse however low the similarity is: the corpus demonstrably contains those
exact words. The OR fallback deliberately does not count, because it matches
chunks that merely share a content word, which is not evidence of anything.

The rescue applies only to the dense gate. Under a real cross-encoder the gate is
left exactly as it was calibrated - the point of this change is to fix the scale
mismatch, not to re-tune a gate that works.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.modules.retrieval.hybrid import Candidate, RetrievalResult

# What the gate measured. Stored on every answer, so a refusal can be explained
# months later without guessing which code path produced it.
GATE_RERANK = "rerank"
GATE_DENSE = "dense"

# Scores on this scale are unbounded logits from a model that read the pair.
SCALE_LOGIT = "logit"
# Scores on this scale are rank-fusion artefacts: comparable within one query,
# meaningless as an absolute measure of relevance.
SCALE_FUSION = "fusion"


@dataclass(frozen=True)
class GateDecision:
    """Whether to call the model, and the evidence for that decision."""

    answerable: bool
    metric: str
    value: float | None
    threshold: float
    keyword_rescue: bool = False

    @property
    def status_reason(self) -> str:
        """The reason recorded on a refused answer.

        One name for both metrics: a reader of a conversation wants to know the
        bot found nothing relevant, and `gate_metric` on the same message says
        which score decided it.
        """
        return "below_relevance_threshold"


def gate_metric_for_scale(score_scale: str) -> str:
    """Which score the gate uses, given what the reranker's scores mean."""
    return GATE_RERANK if score_scale == SCALE_LOGIT else GATE_DENSE


def gate_threshold(metric: str, settings: Settings | None = None) -> float:
    """The threshold that applies to `metric`, from configuration."""
    cfg = settings or get_settings()
    if metric == GATE_RERANK:
        return cfg.rerank_min_score
    return cfg.retrieval_min_dense_similarity


def best_dense_similarity(retrieval: RetrievalResult) -> float | None:
    """The closest chunk's cosine similarity, or None when nothing was found.

    Read from the dense list rather than the fused one: fusion merges in chunks
    the keyword arm found, whose dense_score is None, and `max` over a list
    containing None is not a thing worth debugging at 2am.
    """
    scores = [c.dense_score for c in retrieval.dense if c.dense_score is not None]
    return max(scores) if scores else None


def primary_keyword_hits(retrieval: RetrievalResult) -> int:
    """How many chunks the precise AND keyword query matched.

    Zero when the OR fallback is what produced the keyword list: see the module
    docstring for why a fallback match must not rescue anything.
    """
    if retrieval.keyword_fallback_used:
        return 0
    return len(retrieval.keyword)


def evaluate_gate(
    *,
    score_scale: str,
    reranked: list[Candidate],
    best_rerank_score: float | None,
    retrieval: RetrievalResult,
    settings: Settings | None = None,
) -> GateDecision:
    """Decides whether this question reaches the model."""
    cfg = settings or get_settings()
    metric = gate_metric_for_scale(score_scale)
    threshold = gate_threshold(metric, cfg)

    if not reranked:
        # Nothing was retrieved at all. No score to compare, and nothing to
        # answer from even if there were.
        return GateDecision(answerable=False, metric=metric, value=None, threshold=threshold)

    if metric == GATE_RERANK:
        value = best_rerank_score
        return GateDecision(
            answerable=value is not None and value >= threshold,
            metric=metric,
            value=value,
            threshold=threshold,
        )

    value = best_dense_similarity(retrieval)
    above = value is not None and value >= threshold
    if above:
        return GateDecision(answerable=True, metric=metric, value=value, threshold=threshold)

    rescue = primary_keyword_hits(retrieval) > 0
    return GateDecision(
        answerable=rescue,
        metric=metric,
        value=value,
        threshold=threshold,
        keyword_rescue=rescue,
    )
