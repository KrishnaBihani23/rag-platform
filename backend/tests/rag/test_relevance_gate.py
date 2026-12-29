"""The relevance gate: the decision that stops an off-topic question before it
costs money, and the guard against the bug that made it inert for three days.

The bug worth remembering: RERANK_MIN_SCORE (-4.0) was calibrated for the ONNX
cross-encoder's logits, then RERANKER=noop became the default. Noop's score is
the RRF fusion score, at most about 0.03 - so `score >= -4.0` was true for
everything and the gate never refused anything. Nothing failed, no test broke,
and the only visible symptom was the bill.

`test_the_threshold_matches_the_scale_the_gate_measures` is the test that would
have caught it.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.modules.retrieval.gate import (
    GATE_DENSE,
    GATE_RERANK,
    SCALE_FUSION,
    SCALE_LOGIT,
    best_dense_similarity,
    evaluate_gate,
    gate_metric_for_scale,
    gate_threshold,
    primary_keyword_hits,
)
from app.modules.retrieval.hybrid import RetrievalResult
from app.modules.retrieval.rerank import CrossEncoderReranker, NoopReranker
from tests.rag.conftest import make_candidate


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "RERANK_MIN_SCORE": -4.0,
        "RETRIEVAL_MIN_DENSE_SIMILARITY": 0.40,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _retrieval(
    *,
    dense_scores: list[float] | None = None,
    keyword_hits: int = 0,
    keyword_fallback_used: bool = False,
) -> RetrievalResult:
    result = RetrievalResult()
    for position, score in enumerate(dense_scores or [], start=1):
        candidate = make_candidate(text_=f"dense {position}")
        candidate.dense_rank = position
        candidate.dense_score = score
        result.dense.append(candidate)
    for position in range(1, keyword_hits + 1):
        candidate = make_candidate(text_=f"keyword {position}")
        candidate.keyword_rank = position
        candidate.keyword_score = 0.5
        result.keyword.append(candidate)
    result.keyword_fallback_used = keyword_fallback_used
    result.fused = list(result.dense) + list(result.keyword)
    return result


# --- which gate applies -------------------------------------------------------


def test_a_real_reranker_gates_on_its_own_score() -> None:
    assert gate_metric_for_scale(SCALE_LOGIT) == GATE_RERANK


def test_no_reranking_gates_on_dense_similarity() -> None:
    assert gate_metric_for_scale(SCALE_FUSION) == GATE_DENSE


def test_each_reranker_declares_the_scale_its_scores_are_on() -> None:
    """The gate reads this, so a reranker that lies about it breaks the gate."""
    assert NoopReranker().score_scale == SCALE_FUSION
    assert CrossEncoderReranker().score_scale == SCALE_LOGIT


@pytest.mark.parametrize(
    ("scale", "expected_metric"),
    [(SCALE_LOGIT, GATE_RERANK), (SCALE_FUSION, GATE_DENSE)],
)
def test_the_threshold_matches_the_scale_the_gate_measures(
    scale: str, expected_metric: str
) -> None:
    """THE REGRESSION GUARD.

    Each metric has its own scale, and a threshold from the other one is not
    merely wrong but silently inert. Dense similarity is a cosine: it cannot
    exceed 1.0, and a threshold at or below 0 would pass everything, including
    text that is unrelated or orthogonal to the query. A cross-encoder logit is
    unbounded and routinely negative, so a threshold inside the cosine band
    (0, 1] would refuse almost every real question.
    """
    settings = _settings()
    metric = gate_metric_for_scale(scale)
    assert metric == expected_metric
    threshold = gate_threshold(metric, settings)

    if metric == GATE_DENSE:
        assert 0.0 < threshold <= 1.0, (
            f"the dense gate's threshold is {threshold}, which is not a cosine "
            "similarity: at or below 0 it refuses nothing, above 1 it refuses everything"
        )
    else:
        assert not (0.0 < threshold <= 1.0), (
            f"the rerank gate's threshold is {threshold}, which looks like a cosine "
            "similarity rather than a cross-encoder logit"
        )


def test_the_shipped_default_threshold_is_a_cosine_similarity() -> None:
    """What customers actually run: RERANKER=noop, so the dense gate applies."""
    settings = Settings()  # type: ignore[call-arg]
    assert NoopReranker().score_scale == SCALE_FUSION
    assert 0.0 < settings.retrieval_min_dense_similarity <= 1.0
    # Below every answerable question measured on the demo corpus (min 0.483) and
    # above every off-topic probe (max 0.333). See scripts/calibrate_dense_gate.py.
    assert 0.333 < settings.retrieval_min_dense_similarity < 0.483


# --- the rerank gate, unchanged -------------------------------------------------


def test_the_rerank_gate_answers_above_its_threshold() -> None:
    reranked = [make_candidate()]
    decision = evaluate_gate(
        score_scale=SCALE_LOGIT,
        reranked=reranked,
        best_rerank_score=2.5,
        retrieval=_retrieval(dense_scores=[0.1]),
        settings=_settings(),
    )
    assert decision.answerable
    assert decision.metric == GATE_RERANK
    assert decision.value == 2.5
    assert decision.threshold == -4.0


def test_the_rerank_gate_refuses_below_its_threshold() -> None:
    decision = evaluate_gate(
        score_scale=SCALE_LOGIT,
        reranked=[make_candidate()],
        best_rerank_score=-10.6,
        retrieval=_retrieval(dense_scores=[0.1]),
        settings=_settings(),
    )
    assert not decision.answerable
    assert decision.status_reason == "below_relevance_threshold"


def test_an_exact_keyword_match_does_not_change_the_rerank_gate() -> None:
    """A cross-encoder read the pair and said no. It had the text in front of it,
    so an exact word match adds nothing it did not already see."""
    decision = evaluate_gate(
        score_scale=SCALE_LOGIT,
        reranked=[make_candidate()],
        best_rerank_score=-10.6,
        retrieval=_retrieval(dense_scores=[0.1], keyword_hits=3),
        settings=_settings(),
    )
    assert not decision.answerable
    assert decision.keyword_rescue is False


# --- the dense gate ----------------------------------------------------------------


def test_the_dense_gate_answers_a_question_the_corpus_covers() -> None:
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=0.03,
        retrieval=_retrieval(dense_scores=[0.66, 0.61, 0.52]),
        settings=_settings(),
    )
    assert decision.answerable
    assert decision.metric == GATE_DENSE
    assert decision.value == pytest.approx(0.66)
    assert decision.threshold == pytest.approx(0.40)


def test_the_dense_gate_refuses_an_off_topic_question() -> None:
    """ "Who won the IPL?" scores about 0.24 against a course corpus."""
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        # The fusion score is comfortably above RERANK_MIN_SCORE, which is
        # exactly why it must not be what the gate looks at.
        best_rerank_score=0.0328,
        retrieval=_retrieval(dense_scores=[0.24, 0.21]),
        settings=_settings(),
    )
    assert not decision.answerable
    assert decision.metric == GATE_DENSE
    assert decision.value == pytest.approx(0.24)


def test_the_fusion_score_is_never_what_the_dense_gate_compares() -> None:
    """The bug itself: a fusion score beats RERANK_MIN_SCORE every time."""
    fusion_score = 0.0328
    assert fusion_score >= _settings().rerank_min_score
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=fusion_score,
        retrieval=_retrieval(dense_scores=[0.19]),
        settings=_settings(),
    )
    assert not decision.answerable


def test_a_similarity_exactly_on_the_threshold_is_answered() -> None:
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=0.03,
        retrieval=_retrieval(dense_scores=[0.40]),
        settings=_settings(),
    )
    assert decision.answerable


def test_the_gate_can_be_switched_off_with_a_threshold_of_zero() -> None:
    """What the test suite does: FakeEmbedder's similarities are hash noise."""
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=0.03,
        retrieval=_retrieval(dense_scores=[0.02]),
        settings=_settings(RETRIEVAL_MIN_DENSE_SIMILARITY=0.0),
    )
    assert decision.answerable


# --- the keyword rescue -------------------------------------------------------------


def test_an_exact_keyword_match_rescues_a_low_similarity_question() -> None:
    """A bare fee number embeds to nothing in particular, but the corpus
    demonstrably contains those exact words."""
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=0.03,
        retrieval=_retrieval(dense_scores=[0.22], keyword_hits=2),
        settings=_settings(),
    )
    assert decision.answerable
    assert decision.keyword_rescue is True
    # The value still reports what was measured: the rescue is an override, not
    # a different measurement.
    assert decision.value == pytest.approx(0.22)


def test_the_or_fallback_does_not_rescue_anything() -> None:
    """An OR match means a chunk shares one content word, which is not evidence.
    "Who won the IPL last year?" shares "year" with half the prospectus."""
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=0.03,
        retrieval=_retrieval(dense_scores=[0.22], keyword_hits=5, keyword_fallback_used=True),
        settings=_settings(),
    )
    assert not decision.answerable
    assert decision.keyword_rescue is False


def test_no_rescue_is_recorded_when_the_question_passed_on_its_own() -> None:
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=0.03,
        retrieval=_retrieval(dense_scores=[0.70], keyword_hits=4),
        settings=_settings(),
    )
    assert decision.answerable
    assert decision.keyword_rescue is False


# --- nothing retrieved ------------------------------------------------------------------


@pytest.mark.parametrize("scale", [SCALE_LOGIT, SCALE_FUSION])
def test_an_empty_knowledge_base_is_never_answerable(scale: str) -> None:
    decision = evaluate_gate(
        score_scale=scale,
        reranked=[],
        best_rerank_score=None,
        retrieval=_retrieval(),
        settings=_settings(),
    )
    assert not decision.answerable
    assert decision.value is None


def test_an_empty_knowledge_base_is_not_rescued_by_a_keyword_hit() -> None:
    """Nothing was reranked, so there is nothing to answer from whatever the
    keyword arm found."""
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[],
        best_rerank_score=None,
        retrieval=_retrieval(keyword_hits=3),
        settings=_settings(),
    )
    assert not decision.answerable


# --- the helpers ----------------------------------------------------------------------


def test_best_dense_similarity_ignores_chunks_the_keyword_arm_found() -> None:
    """Fused lists contain chunks with no dense score at all."""
    retrieval = _retrieval(dense_scores=[0.5, 0.3], keyword_hits=2)
    assert best_dense_similarity(retrieval) == pytest.approx(0.5)


def test_best_dense_similarity_is_none_when_nothing_was_retrieved() -> None:
    assert best_dense_similarity(_retrieval()) is None


def test_primary_keyword_hits_counts_only_the_and_query() -> None:
    assert primary_keyword_hits(_retrieval(keyword_hits=3)) == 3
    assert primary_keyword_hits(_retrieval(keyword_hits=3, keyword_fallback_used=True)) == 0
