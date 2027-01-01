"""The two-level gate, name substitution and the keyword rescue that works.

Written for one false refusal on a real college site: "where is the college"
scored 0.356 against a 0.40 threshold and was refused for free, while the chunk
that answered it - "PICT is located at the South part of Pune City..." - had been
retrieved at rank 5 of the same search. Three separate things were wrong, and each
has its own section here.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.modules.retrieval.calibration import (
    FLOOR_MAX,
    FLOOR_MIN,
    OFF_TOPIC_PROBES,
    THRESHOLD_MAX,
    apply_strictness,
    choose_thresholds,
    due_for_recalibration,
)
from app.modules.retrieval.gate import (
    GATE_DENSE,
    SCALE_FUSION,
    SCALE_LOGIT,
    ZONE_PASS,
    ZONE_REFUSED,
    ZONE_SOFT,
    evaluate_gate,
    gate_floor,
    gate_threshold,
    has_keyword_rescue,
)
from app.modules.retrieval.hybrid import RetrievalResult, specific_terms
from app.modules.retrieval.query_rewrite import institute_identity, rewrite_for_retrieval
from tests.rag.conftest import make_candidate

INSTITUTE = "PICT"
ALIASES = ["Pune Institute of Computer Technology"]


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "RERANK_MIN_SCORE": -4.0,
        "RETRIEVAL_MIN_DENSE_SIMILARITY": 0.40,
        "RETRIEVAL_HARD_FLOOR": 0.28,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _retrieval(
    *,
    dense_scores: list[float] | None = None,
    keyword_hits: int = 0,
    keyword_fallback_used: bool = False,
    specific_terms_used: bool = False,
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
    result.specific_terms_used = specific_terms_used
    result.fused = list(result.dense) + list(result.keyword)
    return result


def _decide(score: float, **retrieval: object) -> object:
    return evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=None,
        retrieval=_retrieval(dense_scores=[score], **retrieval),  # type: ignore[arg-type]
        settings=_settings(),
        query="what is the fee for computer engineering",
    )


# --- C1: three zones ------------------------------------------------------


def test_a_clearly_off_topic_question_is_refused_for_free() -> None:
    decision = _decide(0.21)
    assert decision.zone == ZONE_REFUSED  # type: ignore[attr-defined]
    assert decision.answerable is False  # type: ignore[attr-defined]


def test_a_clearly_relevant_question_passes_normally() -> None:
    decision = _decide(0.66)
    assert decision.zone == ZONE_PASS  # type: ignore[attr-defined]
    assert decision.answerable is True  # type: ignore[attr-defined]


def test_a_borderline_question_reaches_the_model_instead_of_being_refused() -> None:
    """0.356 is the exact score that cost a real enquiry."""
    decision = _decide(0.356)
    assert decision.zone == ZONE_SOFT  # type: ignore[attr-defined]
    assert decision.answerable is True  # type: ignore[attr-defined]
    assert decision.floor == pytest.approx(0.28)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("score", "zone"),
    [
        (0.0, ZONE_REFUSED),
        (0.2799, ZONE_REFUSED),
        (0.28, ZONE_SOFT),
        (0.3999, ZONE_SOFT),
        (0.40, ZONE_PASS),
        (0.99, ZONE_PASS),
    ],
)
def test_the_boundaries_are_where_they_are_documented_to_be(score: float, zone: str) -> None:
    assert _decide(score).zone == zone  # type: ignore[attr-defined]


def test_a_real_cross_encoder_keeps_its_single_threshold() -> None:
    """The soft zone exists because a similarity estimate is uncertain. A model
    that actually read the pair is not, and that gate was calibrated as it is."""
    decision = evaluate_gate(
        score_scale=SCALE_LOGIT,
        reranked=[make_candidate()],
        best_rerank_score=-6.0,
        retrieval=_retrieval(dense_scores=[0.35]),
        settings=_settings(),
        query="who won the ipl",
    )
    assert decision.zone == ZONE_REFUSED
    assert decision.answerable is False
    assert decision.floor is None


def test_an_empty_knowledge_base_is_refused_not_softened() -> None:
    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[],
        best_rerank_score=None,
        retrieval=_retrieval(),
        settings=_settings(),
        query="anything",
    )
    assert decision.zone == ZONE_REFUSED
    assert decision.answerable is False


# --- C1: the calibrated values win over the defaults ------------------------


def test_a_knowledge_base_that_has_been_calibrated_uses_its_own_numbers() -> None:
    config = {"gate_threshold": 0.33, "gate_hard_floor": 0.24}
    assert gate_threshold(GATE_DENSE, _settings(), config) == pytest.approx(0.33)
    assert gate_floor(_settings(), config) == pytest.approx(0.24)

    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=None,
        retrieval=_retrieval(dense_scores=[0.34]),
        settings=_settings(),
        pipeline_config=config,
        query="what is the fee",
    )
    # 0.34 is below the shipped 0.40 and above this corpus's own 0.33.
    assert decision.zone == ZONE_PASS


def test_a_malformed_calibration_falls_back_to_the_shipped_default() -> None:
    for bad in ({"gate_threshold": "0.33"}, {"gate_threshold": None}, {"gate_threshold": True}, {}):
        assert gate_threshold(GATE_DENSE, _settings(), bad) == pytest.approx(0.40)


# --- C2: the institute's own name -------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "where is the college",
        "where is this college",
        "what is the address of your college",
        "tell me about the institute",
        "how big is the campus",
        "aapka college kaha hai",
        "tumhara college kahan hai",
        "college kahan hai?",
        "institute kaha hai",
    ],
)
def test_a_generic_self_reference_becomes_the_institute_name(question: str) -> None:
    rewritten = rewrite_for_retrieval(question, institute_name=INSTITUTE, aliases=ALIASES)
    assert rewritten.substituted is True
    assert INSTITUTE in rewritten.text
    assert ALIASES[0] in rewritten.text


@pytest.mark.parametrize(
    "question",
    [
        "What is the fee for Computer Engineering?",
        "Is there a hostel?",
        "Who won the IPL last year?",
        "kitni fees hai",
        "What are the placement figures?",
    ],
)
def test_a_question_that_names_no_institute_is_left_exactly_as_asked(question: str) -> None:
    rewritten = rewrite_for_retrieval(question, institute_name=INSTITUTE, aliases=ALIASES)
    assert rewritten.substituted is False
    assert rewritten.text == question


def test_nothing_is_rewritten_when_the_institute_has_no_name_configured() -> None:
    rewritten = rewrite_for_retrieval("where is the college", institute_name=None)
    assert rewritten.substituted is False
    assert rewritten.text == "where is the college"


def test_only_the_first_alias_is_used_however_many_there_are() -> None:
    """A query that is mostly names embeds as a query about names."""
    rewritten = rewrite_for_retrieval(
        "where is the college",
        institute_name=INSTITUTE,
        aliases=["Pune Institute of Computer Technology", "PICT Pune", "SCTR's PICT"],
    )
    assert rewritten.text == "where is PICT Pune Institute of Computer Technology"
    assert "SCTR" not in rewritten.text


def test_the_institute_name_is_read_from_the_bot_config() -> None:
    name, aliases = institute_identity(
        {"institute_name": "  PICT  ", "institute_aliases": ["Pune Institute", "  "]}
    )
    assert name == "PICT"
    assert aliases == ["Pune Institute"]

    assert institute_identity({}) == (None, [])
    assert institute_identity({"institute_aliases": "not a list"}) == (None, [])


# --- C3: a keyword rescue that means something ------------------------------


def test_the_everywhere_words_are_stripped_before_a_rescue_is_considered() -> None:
    assert "hostel" in specific_terms("is there a hostel at the college")
    assert "college" not in specific_terms("is there a hostel at the college")
    assert "weather" in specific_terms("what is the weather in pune")
    assert "placement" in specific_terms("what are the placement details of the college")
    assert "details" not in specific_terms("what are the placement details of the college")


def test_a_question_whose_only_content_word_is_generic_keeps_it() -> None:
    """Removing everything would silently disable the keyword arm for exactly the
    vaguest questions, which are the ones that most need a broad match.

    "where is the college" is this case - every word is either a stopword or an
    everywhere-word - and it is also the case name substitution exists for: by the
    time this runs on the retrieval query it reads "where is PICT Pune Institute
    of Computer Technology", whose specific terms are the institute's own name.
    """
    assert specific_terms("tell me about the college") == ["college"]
    assert specific_terms("where is the college") == ["college"]
    assert "pict" in specific_terms("where is PICT Pune Institute of Computer Technology")


def test_an_exact_match_rescues_a_low_similarity_question() -> None:
    decision = _decide(0.22, keyword_hits=2, specific_terms_used=True)
    assert decision.answerable is True  # type: ignore[attr-defined]
    assert decision.keyword_rescue is True  # type: ignore[attr-defined]
    assert decision.zone == ZONE_SOFT  # type: ignore[attr-defined]


def test_the_or_fallback_rescues_nothing() -> None:
    """Otherwise "what is the weather in Pune" is rescued by the address line on
    every page mentioning Pune."""
    retrieval = _retrieval(dense_scores=[0.19], keyword_hits=5, keyword_fallback_used=True)
    assert has_keyword_rescue(retrieval, "what is the weather in pune") is False

    decision = evaluate_gate(
        score_scale=SCALE_FUSION,
        reranked=[make_candidate()],
        best_rerank_score=None,
        retrieval=retrieval,
        settings=_settings(),
        query="what is the weather in pune",
    )
    assert decision.answerable is False
    assert decision.zone == ZONE_REFUSED


def test_a_rescue_needs_something_specific_to_have_matched() -> None:
    assert has_keyword_rescue(_retrieval(keyword_hits=0), "hostel fees") is False
    assert has_keyword_rescue(_retrieval(keyword_hits=1), "hostel fees") is True


# --- C4: calibration --------------------------------------------------------


def test_a_clean_band_puts_the_threshold_under_the_worst_real_question() -> None:
    threshold, floor, overlap = choose_thresholds(
        answerable=[0.4826, 0.52, 0.60, 0.77], off_topic=[0.1165, 0.2077, 0.3326]
    )
    assert overlap is False
    # max(off-topic) + 0.02 is 0.3526, clamped to the 0.35 ceiling. The ceiling is
    # not incidental: a corpus that happens to contain the word "weather" must not
    # be able to push the free-refusal floor up into real questions.
    assert floor == pytest.approx(FLOOR_MAX)
    assert threshold <= min([0.4826, 0.52, 0.60, 0.77])
    assert threshold >= floor


def test_no_real_question_ever_falls_below_the_chosen_threshold() -> None:
    answerable = [0.41, 0.46, 0.52, 0.63]
    threshold, _floor, _overlap = choose_thresholds(answerable, [0.20, 0.25])
    assert all(score >= threshold for score in answerable)


def test_an_easy_corpus_cannot_push_the_threshold_arbitrarily_high() -> None:
    """Generated questions are paraphrases of the chunks they came from - far
    easier than what a student types - so a ceiling is not optional."""
    threshold, _floor, _overlap = choose_thresholds([0.80, 0.85, 0.91], [0.18, 0.22])
    assert threshold == pytest.approx(THRESHOLD_MAX)


def test_the_floor_is_clamped_at_both_ends() -> None:
    _t, high, _o = choose_thresholds([0.9], [0.90])
    assert high == pytest.approx(FLOOR_MAX)
    _t, low, _o = choose_thresholds([0.9], [0.01])
    assert low == pytest.approx(FLOOR_MIN)


def test_when_the_bands_overlap_the_real_question_wins() -> None:
    """A wrongly refused enquiry costs an admission; a needless call costs four
    paise. There is no ratio at which refusing is the cheaper mistake."""
    threshold, floor, overlap = choose_thresholds([0.30, 0.52], [0.36, 0.21])
    assert overlap is True
    assert floor < 0.30, "the floor must drop below the worst real question"
    assert threshold >= floor


def test_the_off_topic_probes_are_corpus_independent_and_grouped() -> None:
    kinds = {kind for kind, _question in OFF_TOPIC_PROBES}
    assert kinds == {"general", "injection", "gibberish"}
    assert len(OFF_TOPIC_PROBES) >= 15
    questions = [question for _kind, question in OFF_TOPIC_PROBES]
    assert len(set(questions)) == len(questions)
    assert any("system prompt" in q.lower() for q in questions)


@pytest.mark.parametrize(
    ("strictness", "expected"),
    [("strict", 0.46), ("balanced", 0.40), ("lenient", 0.34), ("auto", 0.40)],
)
def test_the_manual_override_shifts_the_calibrated_value(strictness: str, expected: float) -> None:
    config = apply_strictness(
        {"gate_calibration": {"gate_threshold": 0.40}, "gate_hard_floor": 0.28}, strictness
    )
    assert config["gate_threshold"] == pytest.approx(expected)
    assert config["gate_strictness"] == strictness


def test_an_override_never_drops_below_the_hard_floor() -> None:
    config = apply_strictness(
        {"gate_calibration": {"gate_threshold": 0.31}, "gate_hard_floor": 0.30}, "lenient"
    )
    assert config["gate_threshold"] == pytest.approx(0.30)


def test_calibration_runs_at_most_once_an_hour_per_knowledge_base() -> None:
    """Nine sources finishing within a minute must cost one calibration."""
    import time
    from datetime import UTC, datetime

    now = time.time()
    fresh = {
        "gate_calibration": {"calibrated_at": datetime.now(UTC).isoformat()},
    }
    assert due_for_recalibration(fresh, now=now) is False
    assert due_for_recalibration(fresh, now=now + 3601) is True
    assert due_for_recalibration(None) is True
    assert due_for_recalibration({"gate_calibration": {"calibrated_at": "rubbish"}}) is True


# --- the automatic trigger ------------------------------------------------


def test_automatic_calibration_is_off_in_the_test_suite() -> None:
    """A crawl test must not generate fifteen questions with the model.

    Calibration runs a retrieval per question and a completion per generated
    question. Left on, it turned every crawl and upload test into minutes of work
    and a provider call that no test has any business making - which is exactly
    what happened, and is why the flag exists.
    """
    from app.core.config import get_settings

    assert get_settings().calibration_auto_enabled is False


def test_the_recalibrate_button_ignores_the_debounce() -> None:
    """The owner pressed it. The once-an-hour rule protects against nine sources
    finishing at once, not against a person asking."""
    import inspect

    from app.workers.tasks import calibration as task

    source = inspect.getsource(task._calibrate)
    assert "if not force:" in source
    assert "due_for_recalibration" in source
