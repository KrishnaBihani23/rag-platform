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

TWO LEVELS, NOT ONE. A single threshold was still wrong, and a real test on a
real college site showed how: "where is the college" scored 0.356 against a
threshold of 0.40 and was refused, even though the FAQ chunk "PICT is located at
the South part of Pune City..." had been retrieved at rank 5. The answer was
right there and the gate threw it away. The question said "the college"; the
content said "PICT".

Two things follow, and both are implemented:

  * `institute_name` substitution before retrieval (see query_rewrite) raises
    that similarity by naming the institute the way its own pages do.
  * The gate has a FLOOR as well as a threshold, and a soft zone between them:

        value < floor      -> refuse, free, no model call
        floor <= v < gate  -> SOFT: call the model with the sources it found and
                              let it decide. It refuses by itself when the
                              sources do not answer - that is what answer_v2 is
                              for, and it is measured: correct_refusal is 1.0 on
                              the eval set.
        value >= gate      -> answer normally

The asymmetry is deliberate and it is an economic argument, not a technical one.
A wrongly refused enquiry is a student who goes to another college; a needless
model call costs about four paise. There is no ratio at which refusing a real
question is the cheaper mistake, so the uncertain band is spent on the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.modules.retrieval.hybrid import Candidate, RetrievalResult, specific_terms

# What the gate measured. Stored on every answer, so a refusal can be explained
# months later without guessing which code path produced it.
GATE_RERANK = "rerank"
GATE_DENSE = "dense"

# Scores on this scale are unbounded logits from a model that read the pair.
SCALE_LOGIT = "logit"
# Scores on this scale are rank-fusion artefacts: comparable within one query,
# meaningless as an absolute measure of relevance.
SCALE_FUSION = "fusion"

# Which band the score fell in. Recorded on every answer and shown in the debug
# panel, because "the model was never called" and "the model was called and chose
# to refuse" look identical to a customer and need completely different fixes.
ZONE_REFUSED = "refused"
ZONE_SOFT = "soft"
ZONE_PASS = "pass"


@dataclass(frozen=True)
class GateDecision:
    """Whether to call the model, and the evidence for that decision."""

    answerable: bool
    metric: str
    value: float | None
    threshold: float
    keyword_rescue: bool = False
    zone: str = ZONE_PASS
    floor: float | None = None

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


def gate_threshold(
    metric: str,
    settings: Settings | None = None,
    pipeline_config: Mapping[str, object] | None = None,
) -> float:
    """The threshold that applies to `metric`.

    A knowledge base's own calibrated value wins over the configured default. The
    default was calibrated on one demo institute's corpus, which is exactly the
    kind of number that does not transfer: a different site, a different writing
    style and a different embedding of the same question all move it. See
    `calibration.py`.
    """
    cfg = settings or get_settings()
    if metric == GATE_RERANK:
        return cfg.rerank_min_score
    calibrated = _float_from(pipeline_config, "gate_threshold")
    if calibrated is not None:
        return calibrated
    return cfg.retrieval_min_dense_similarity


def gate_floor(
    settings: Settings | None = None,
    pipeline_config: Mapping[str, object] | None = None,
) -> float:
    """Below this, refuse for free. Only meaningful for the dense gate."""
    cfg = settings or get_settings()
    calibrated = _float_from(pipeline_config, "gate_hard_floor")
    if calibrated is not None:
        return calibrated
    return cfg.retrieval_hard_floor


def _float_from(config: Mapping[str, object] | None, key: str) -> float | None:
    """A float from a jsonb blob, or None if it is absent or not a number."""
    if not config:
        return None
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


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


def has_keyword_rescue(retrieval: RetrievalResult, query: str | None = None) -> bool:
    """Whether exact-word evidence should override a low similarity score.

    True when the keyword arm's hits came from an AND query - either the full
    question or, far more often, the AND of its SPECIFIC terms (content words with
    the everywhere-words removed; see hybrid.specific_terms). An AND match means
    the corpus contains every one of those words, which is direct evidence and not
    a similarity estimate.

    The OR fallback is excluded, and that exclusion is the whole point. An OR
    query matches a chunk that shares any one content word, so "what is the
    weather in Pune" would be "rescued" by the address line on every page
    mentioning Pune. Under AND semantics it is rescued only if some chunk contains
    both "weather" and "pune", which no institute's corpus does.
    """
    if retrieval.keyword_fallback_used:
        return False
    if not retrieval.keyword:
        return False
    # A question with no specific terms at all ("what about it?") has nothing to
    # be rescued on, whatever matched.
    return query is None or bool(specific_terms(query))


def evaluate_gate(
    *,
    score_scale: str,
    reranked: list[Candidate],
    best_rerank_score: float | None,
    retrieval: RetrievalResult,
    settings: Settings | None = None,
    pipeline_config: Mapping[str, object] | None = None,
    query: str | None = None,
) -> GateDecision:
    """Decides whether this question reaches the model."""
    cfg = settings or get_settings()
    metric = gate_metric_for_scale(score_scale)
    threshold = gate_threshold(metric, cfg, pipeline_config)

    if not reranked:
        # Nothing was retrieved at all. No score to compare, and nothing to
        # answer from even if there were.
        return GateDecision(
            answerable=False,
            metric=metric,
            value=None,
            threshold=threshold,
            zone=ZONE_REFUSED,
        )

    if metric == GATE_RERANK:
        # A real cross-encoder read every pair. There is no band of uncertainty
        # worth spending a model call on, and this gate was calibrated as it
        # stands - so it keeps its single threshold.
        value = best_rerank_score
        answerable = value is not None and value >= threshold
        return GateDecision(
            answerable=answerable,
            metric=metric,
            value=value,
            threshold=threshold,
            zone=ZONE_PASS if answerable else ZONE_REFUSED,
        )

    floor = gate_floor(cfg, pipeline_config)
    value = best_dense_similarity(retrieval)

    if value is not None and value >= threshold:
        return GateDecision(
            answerable=True,
            metric=metric,
            value=value,
            threshold=threshold,
            zone=ZONE_PASS,
            floor=floor,
        )

    # Exact words beat any similarity score. If the precise AND query matched,
    # the corpus demonstrably contains those terms.
    rescue = has_keyword_rescue(retrieval, query)
    if rescue:
        return GateDecision(
            answerable=True,
            metric=metric,
            value=value,
            threshold=threshold,
            keyword_rescue=True,
            zone=ZONE_SOFT,
            floor=floor,
        )

    if value is not None and value >= floor:
        # The soft zone: plausible but not convincing. The model gets the sources
        # and decides for itself, because a wrongly refused enquiry costs an
        # admission and this call costs four paise.
        return GateDecision(
            answerable=True,
            metric=metric,
            value=value,
            threshold=threshold,
            zone=ZONE_SOFT,
            floor=floor,
        )

    return GateDecision(
        answerable=False,
        metric=metric,
        value=value,
        threshold=threshold,
        zone=ZONE_REFUSED,
        floor=floor,
    )
