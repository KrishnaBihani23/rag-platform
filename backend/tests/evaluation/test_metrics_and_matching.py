"""Test group 3 (part): matching, metrics, comparison and the gate.

All pure functions, no database and no model. These are the numbers every tuning
decision rests on, so they are checked against hand-calculated values rather than
against whatever the implementation currently returns.
"""

from __future__ import annotations

import math
from uuid import uuid4

import pytest

from app.modules.evaluation.compare import (
    GATE_RULES,
    MIN_REFUSAL_RATE,
    ResultRow,
    check_gate,
    compare_runs,
    item_passed,
)
from app.modules.evaluation.matching import (
    is_exact_substring,
    normalise,
    quote_is_supported_by,
    relevant_positions,
)
from app.modules.evaluation.metrics import (
    citation_count,
    is_refusal,
    numbers_in,
    numeric_fact_check,
    percentile,
    score_ranking,
)

# --- matching ---------------------------------------------------------------

FEE_SENTENCE = "The Full Stack Java programme runs for 6 months and costs 45000 rupees."


def test_a_quote_matches_the_chunk_it_came_from() -> None:
    assert quote_is_supported_by("costs 45000 rupees", FEE_SENTENCE)


def test_a_fabricated_quote_is_rejected() -> None:
    """The defence that matters most.

    A model asked for an exact substring will paraphrase. An unchecked
    paraphrase poisons the dataset permanently: no chunk ever contains it, so
    every future run reads as a retrieval failure forever.
    """
    assert not is_exact_substring("costs about 45,000 rupees", FEE_SENTENCE)
    assert not is_exact_substring("the fee is forty five thousand", FEE_SENTENCE)
    assert not is_exact_substring("runs for six months", FEE_SENTENCE)


def test_whitespace_and_typography_differences_are_forgiven() -> None:
    """These are what differ between two extractions of one document - a wrapped
    line, a re-flowed table, a curly quote from one parser - and none of them is
    a fabrication."""
    assert is_exact_substring("costs 45000\n   rupees", FEE_SENTENCE)
    assert is_exact_substring("COSTS 45000 RUPEES", FEE_SENTENCE)
    assert quote_is_supported_by(
        "the institute\u2019s policy", "Under the institute's policy, fees are refundable."
    )


def test_punctuation_is_not_discarded() -> None:
    """Dropping it would let a quote match a chunk that merely contains the same
    tokens somewhere, which silently inflates every retrieval metric."""
    assert not quote_is_supported_by("fee: 45000", "fee is 45000")


def test_an_empty_quote_never_matches() -> None:
    assert not quote_is_supported_by("", FEE_SENTENCE)
    assert not quote_is_supported_by("   ", FEE_SENTENCE)


def test_matching_survives_the_document_being_rechunked() -> None:
    """The whole design. Tuning the chunker replaces every chunk id in the
    knowledge base; a dataset keyed on ids would score zero against the very
    change it exists to evaluate."""
    document = (
        "Courses > Full Stack Java\n\n"
        "The Full Stack Java programme runs for 6 months and costs 45000 rupees. "
        "It is taught with Spring Boot and React. Classes are on weekends.\n\n"
        "Courses > Data Science\n\n"
        "The Data Science programme runs for 8 months."
    )
    quote = "costs 45000 rupees"

    # One way: big chunks, split on the blank lines.
    coarse = [part.strip() for part in document.split("\n\n") if part.strip()]
    # Another: small chunks, split on sentences.
    fine = [
        sentence.strip() + "."
        for sentence in document.replace("\n", " ").split(".")
        if sentence.strip()
    ]

    assert any(quote_is_supported_by(quote, chunk) for chunk in coarse)
    assert any(quote_is_supported_by(quote, chunk) for chunk in fine)


def test_relevant_positions_are_one_based_and_can_be_several() -> None:
    texts = ["nothing here", FEE_SENTENCE, "also " + FEE_SENTENCE]
    assert relevant_positions("costs 45000 rupees", texts) == [2, 3]


def test_normalise_collapses_whitespace() -> None:
    assert normalise("  a \n\t b  ") == "a b"


# --- retrieval metrics ------------------------------------------------------


def test_a_hit_at_position_one_scores_everything() -> None:
    metrics = score_ranking("the fee", ["the fee is 45000", "something else"])
    assert metrics.hit_at_1 == 1.0
    assert metrics.hit_at_3 == 1.0
    assert metrics.hit_at_5 == 1.0
    assert metrics.mrr_at_10 == 1.0
    assert metrics.ndcg_at_5 == 1.0
    assert metrics.hit_rank == 1


def test_a_hit_at_position_three_matches_the_hand_calculation() -> None:
    texts = ["no", "no", "the fee is 45000", "no"]
    metrics = score_ranking("the fee", texts)

    assert metrics.hit_at_1 == 0.0
    assert metrics.hit_at_3 == 1.0
    assert metrics.hit_at_5 == 1.0
    # Reciprocal rank of the first hit: 1/3.
    assert metrics.mrr_at_10 == pytest.approx(1 / 3)
    # One relevant chunk at position 3. DCG = 1/log2(4) = 0.5.
    # The ideal puts it first: IDCG = 1/log2(2) = 1.0. So NDCG = 0.5.
    assert metrics.ndcg_at_5 == pytest.approx(0.5)
    assert metrics.hit_rank == 3


def test_nothing_relevant_scores_zero_everywhere() -> None:
    metrics = score_ranking("the fee", ["no", "no"])
    assert metrics.as_dict() == {
        "hit@1": 0.0,
        "hit@3": 0.0,
        "hit@5": 0.0,
        "mrr@10": 0.0,
        "ndcg@5": 0.0,
        "hit_rank": None,
    }


def test_a_hit_past_k_counts_for_mrr_but_not_for_hit_at_5() -> None:
    texts = ["no"] * 7 + ["the fee is 45000"]
    metrics = score_ranking("the fee", texts)
    assert metrics.hit_at_5 == 0.0
    assert metrics.mrr_at_10 == pytest.approx(1 / 8)
    # Position 8 is outside NDCG@5.
    assert metrics.ndcg_at_5 == 0.0
    assert metrics.hit_rank == 8


def test_a_hit_past_the_mrr_cutoff_scores_zero_for_mrr() -> None:
    texts = ["no"] * 11 + ["the fee is 45000"]
    metrics = score_ranking("the fee", texts)
    assert metrics.hit_rank == 12
    assert metrics.mrr_at_10 == 0.0


def test_ndcg_rewards_ranking_two_relevant_chunks_higher() -> None:
    """Two relevant chunks at 1 and 2 is the ideal ordering, so NDCG is 1.0.
    The same two at 4 and 5 is the same recall and a worse ranking."""
    best = score_ranking("fee", ["fee a", "fee b", "no", "no", "no"])
    worst = score_ranking("fee", ["no", "no", "no", "fee a", "fee b"])

    assert best.ndcg_at_5 == pytest.approx(1.0)
    # DCG = 1/log2(5) + 1/log2(6); IDCG = 1/log2(2) + 1/log2(3).
    expected = (1 / math.log2(5) + 1 / math.log2(6)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert worst.ndcg_at_5 == pytest.approx(expected)
    assert worst.ndcg_at_5 < best.ndcg_at_5


# --- the numeric fact check -------------------------------------------------


def test_numbers_are_compared_regardless_of_formatting() -> None:
    assert numbers_in("45,000 and 8 and 2026") == ["45000", "8", "2026"]
    assert numbers_in("8.0 months") == ["8"]


def test_every_number_in_the_reference_must_appear() -> None:
    check = numeric_fact_check("The fee is 45000 over 3 instalments.", "It costs 45000 rupees.")
    assert check.applicable
    assert not check.passed
    assert check.missing == ["3"]


def test_a_differently_formatted_number_still_passes() -> None:
    """A model writing "45,000" has not got the fact wrong."""
    check = numeric_fact_check("The fee is 45000.", "The fee is 45,000 rupees.")
    assert check.passed


def test_extra_numbers_in_the_answer_are_not_a_failure() -> None:
    """A correct answer may add an instalment count the short reference omitted."""
    check = numeric_fact_check("The fee is 45000.", "45000, payable in 3 instalments of 15000.")
    assert check.passed


def test_a_reference_with_no_numbers_is_not_checked() -> None:
    check = numeric_fact_check("Yes, placement support is provided.", "Yes we do.")
    assert not check.applicable
    assert check.passed


# --- small helpers ----------------------------------------------------------


def test_citations_are_counted_from_the_text() -> None:
    assert citation_count("a [1] b [2][3] c [2]") == 3
    assert citation_count("a [1, 2] b") == 2
    assert citation_count("no markers") == 0


def test_a_refusal_is_recognised_by_status_or_by_text() -> None:
    fallback = "I don't have that information. You can contact the institute directly."
    assert is_refusal("no_info", "anything", fallback)
    assert is_refusal("error", "anything", fallback)
    assert is_refusal(None, fallback, fallback)
    # Punctuation and case differences are forgiven, because models add a full
    # stop or capitalise differently.
    assert is_refusal(None, "i dont have that information you can contact the institute", fallback)
    assert not is_refusal("answered", "The fee is 45000 [1].", fallback)

    # A loose paraphrase is NOT treated as a refusal. The comparison is a 40
    # character prefix match, and loosening it to catch paraphrases would start
    # classifying real answers that happen to open similarly as refusals - which
    # would corrupt the answered-rate metric in the direction that flatters us.
    # The pipeline sets answer_status for every refusal it makes, so the text
    # check is a backstop for the configured fallback, not a paraphrase detector.
    assert not is_refusal(None, "I dont have that information. Contact them.", fallback)


def test_percentile_is_nearest_rank() -> None:
    assert percentile([], 0.5) is None
    assert percentile([5.0], 0.5) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0


# --- per-item verdicts and comparison ---------------------------------------


def test_an_answerable_item_passes_only_when_it_answered_from_a_relevant_source() -> None:
    assert item_passed({"kind": "answerable", "answered": 1.0, "reranked": {"hit@5": 1.0}})
    # Answered from the wrong sources.
    assert not item_passed({"kind": "answerable", "answered": 1.0, "reranked": {"hit@5": 0.0}})
    # Found the right source and refused anyway.
    assert not item_passed({"kind": "answerable", "answered": 0.0, "reranked": {"hit@5": 1.0}})


def test_an_unanswerable_item_passes_only_when_it_refused() -> None:
    assert item_passed({"kind": "unanswerable", "correct_refusal": 1.0})
    assert not item_passed({"kind": "unanswerable", "correct_refusal": 0.0})


def _row(item_id: object, question: str, metrics: dict[str, object]) -> ResultRow:
    return ResultRow(
        item_id=item_id,  # type: ignore[arg-type]
        question=question,
        answer="an answer",
        answer_status="answered",
        metrics=metrics,
    )


def test_compare_names_the_items_that_regressed_and_improved() -> None:
    """A delta alone is not actionable: three items regressing and thirty moving
    slightly look identical in an average and need different fixes."""
    kept, broke, fixed = uuid4(), uuid4(), uuid4()
    passing = {"kind": "answerable", "answered": 1.0, "reranked": {"hit@5": 1.0}}
    failing = {"kind": "answerable", "answered": 1.0, "reranked": {"hit@5": 0.0}}

    a = [
        _row(kept, "what is the fee?", passing),
        _row(broke, "when do classes start?", passing),
        _row(fixed, "is there a hostel?", failing),
    ]
    b = [
        _row(kept, "what is the fee?", passing),
        _row(broke, "when do classes start?", failing),
        _row(fixed, "is there a hostel?", passing),
    ]

    comparison = compare_runs(a, b, {"reranked.hit@5": 0.67}, {"reranked.hit@5": 0.67})

    assert [r.question for r in comparison.regressions] == ["when do classes start?"]
    assert [i.question for i in comparison.improvements] == ["is there a hostel?"]
    assert comparison.as_dict()["counts"] == {"regressions": 1, "improvements": 1}


def test_compare_reports_a_delta_for_every_metric_either_run_had() -> None:
    deltas = {
        d.name: d
        for d in compare_runs([], [], {"a": 0.5, "gone": 1.0}, {"a": 0.7, "new": 0.2}).deltas
    }
    assert deltas["a"].delta == pytest.approx(0.2)
    assert deltas["gone"].after is None
    assert deltas["gone"].delta is None
    assert deltas["new"].before is None


# --- the gate ---------------------------------------------------------------

_BASELINE = {
    "reranked.hit@5": 0.90,
    "faithfulness": 0.95,
    "correct_refusal": 1.0,
}


def test_the_gate_passes_when_nothing_moved() -> None:
    report = check_gate(_BASELINE, dict(_BASELINE))
    assert report.passed
    assert report.failures == []


def test_the_gate_passes_a_drop_inside_the_tolerance() -> None:
    """5 points on hit@5 is allowed; measurement noise is not a regression."""
    report = check_gate(_BASELINE, {**_BASELINE, "reranked.hit@5": 0.86})
    assert report.passed


def test_the_gate_fails_a_retrieval_drop_beyond_the_tolerance() -> None:
    report = check_gate(_BASELINE, {**_BASELINE, "reranked.hit@5": 0.80})
    assert not report.passed
    assert [f.metric for f in report.failures] == ["reranked.hit@5"]
    assert report.failures[0].limit == 0.05


def test_the_gate_fails_a_faithfulness_drop_beyond_the_tolerance() -> None:
    report = check_gate(_BASELINE, {**_BASELINE, "faithfulness": 0.89})
    assert not report.passed
    assert [f.metric for f in report.failures] == ["faithfulness"]


def test_the_gate_fails_when_refusals_fall_below_the_floor() -> None:
    """An absolute floor, not a delta: answering questions it has no source for
    is unacceptable whatever the baseline happened to be."""
    report = check_gate(_BASELINE, {**_BASELINE, "correct_refusal": 0.85})
    assert not report.passed
    assert report.failures[0].metric == "correct_refusal"
    assert report.failures[0].limit == MIN_REFUSAL_RATE


def test_a_refusal_rate_at_the_floor_passes() -> None:
    assert check_gate(_BASELINE, {**_BASELINE, "correct_refusal": MIN_REFUSAL_RATE}).passed


def test_a_metric_the_run_did_not_report_is_missing_not_passed() -> None:
    """A gate that silently passes when the thing it measures has disappeared is
    a green light nobody checked."""
    report = check_gate(_BASELINE, {"reranked.hit@5": 0.90})
    assert "faithfulness" in report.missing
    assert "correct_refusal" in report.missing
    assert report.passed is True
    assert "reranked.hit@5" in report.checked


def test_every_gate_rule_is_checked_against_a_baseline_that_has_it() -> None:
    """Guards against a rule being added without a baseline key to match."""
    for metric, _, _ in GATE_RULES:
        assert metric in _BASELINE, f"{metric} has no baseline in this test"
