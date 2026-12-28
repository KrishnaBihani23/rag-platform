"""The judge: its token accounting, and how it fails.

The accounting test is a regression test for a bug that made every cost figure
wrong: the judge kept running token totals on the instance and reported them per
item, so with one judge shared across a run, item N was charged for items 1..N.
A 59-item run reported Rs 136.94 against a true spend nearer Rs 5, which is the
difference between "this is affordable" and "stop the sweep".
"""

from __future__ import annotations

import json

import pytest

from app.modules.evaluation.judge import JudgeSample, JudgeScores, LLMJudge
from app.modules.generation.llm import ChatMessage, FakeLLM, LLMError, StreamResult
from app.modules.ingestion.embedding import FakeEmbedder

TOKENS_IN_PER_CALL = 10
TOKENS_OUT_PER_CALL = 5


class CountingLLM(FakeLLM):
    """Reports fixed usage per call and a scripted reply per prompt kind."""

    def __init__(self, *, fail: bool = False, garbage: bool = False) -> None:
        super().__init__()
        self.calls = []  # type: ignore[assignment]
        self._fail = fail
        self._garbage = garbage

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        result: StreamResult | None = None,
    ) -> str:
        self.calls.append(list(messages))
        if self._fail:
            raise LLMError("llm_unavailable", "down")
        prompt = messages[-1].content
        if self._garbage:
            text = "I'm afraid I can't do that."
        elif "individual factual claims" in prompt and "REFERENCE ANSWER" in prompt:
            text = json.dumps({"claims": [{"claim": "a", "attributed": True}]})
        elif "invented anything" in prompt:
            text = json.dumps(
                {"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]}
            )
        elif "most directly a reply to" in prompt:
            text = json.dumps({"questions": ["what is the fee?"]})
        elif "useful for answering" in prompt:
            text = json.dumps({"verdicts": [{"passage": 1, "useful": True}]})
        else:
            text = "{}"
        if result is not None:
            result.usage.tokens_in = TOKENS_IN_PER_CALL
            result.usage.tokens_out = TOKENS_OUT_PER_CALL
            result.text = text
        return text


def _sample(n: int = 0) -> JudgeSample:
    return JudgeSample(
        question=f"question {n}",
        answer="The fee is 45000 rupees [1].",
        contexts=["The Full Stack Java programme costs 45000 rupees."],
        reference_answer="It costs 45000 rupees.",
    )


async def test_each_item_is_charged_only_for_its_own_calls() -> None:
    """THE regression test. One judge, three items, identical work each: the
    third item must not be charged for the first two."""
    judge = LLMJudge(CountingLLM(), FakeEmbedder())

    first = await judge.score(_sample(1))
    second = await judge.score(_sample(2))
    third = await judge.score(_sample(3))

    assert first.tokens_in > 0
    assert first.tokens_in == second.tokens_in == third.tokens_in
    assert first.tokens_out == second.tokens_out == third.tokens_out
    # Four judge calls per answerable item: faithfulness, precision, recall,
    # relevancy.
    assert first.tokens_in == 4 * TOKENS_IN_PER_CALL


async def test_all_four_metrics_are_scored() -> None:
    scores = await LLMJudge(CountingLLM(), FakeEmbedder()).score(_sample())

    # Two claims, one supported.
    assert scores.faithfulness == pytest.approx(0.5)
    # One passage, useful, at rank 1.
    assert scores.context_precision == pytest.approx(1.0)
    # One reference claim, attributed.
    assert scores.context_recall == pytest.approx(1.0)
    # Embedding similarity of a reverse-engineered question against the real one.
    assert scores.answer_relevancy is not None
    assert 0.0 <= scores.answer_relevancy <= 1.0
    assert scores.as_dict()["judge_prompt_version"]


async def test_a_judge_failure_is_skipped_rather_than_scored_zero() -> None:
    """Averaging a failed judge call in as a zero would read as a quality
    regression - the one thing an evaluation framework must not invent."""
    scores = await LLMJudge(CountingLLM(fail=True), FakeEmbedder()).score(_sample())

    assert scores.faithfulness is None
    assert scores.context_precision is None
    assert scores.context_recall is None
    assert scores.answer_relevancy is None
    assert set(scores.skipped) >= {
        "faithfulness",
        "context_precision",
        "context_recall",
        "answer_relevancy",
    }


async def test_a_non_json_reply_is_skipped_not_crashed() -> None:
    scores = await LLMJudge(CountingLLM(garbage=True), FakeEmbedder()).score(_sample())
    assert scores.faithfulness is None
    assert "faithfulness" in scores.skipped


async def test_an_item_with_no_context_skips_the_context_metrics() -> None:
    """There is nothing to be faithful to, and nothing to measure precision over."""
    judge = LLMJudge(CountingLLM(), FakeEmbedder())
    scores = await judge.score(
        JudgeSample(question="q", answer="an answer", contexts=[], reference_answer="r")
    )

    assert scores.faithfulness is None
    assert scores.context_precision is None
    assert scores.context_recall is None
    assert scores.skipped["faithfulness"] == "no context was retrieved"
    # Relevancy needs no context, so it is still scored.
    assert scores.answer_relevancy is not None


async def test_an_item_with_no_reference_answer_skips_recall() -> None:
    scores = await LLMJudge(CountingLLM(), FakeEmbedder()).score(
        JudgeSample(question="q", answer="a", contexts=["c"], reference_answer=None)
    )
    assert scores.context_recall is None
    assert scores.skipped["context_recall"] == "the item has no reference answer"


def test_a_fresh_scores_object_starts_at_zero() -> None:
    assert JudgeScores().tokens_in == 0
    assert JudgeScores().tokens_out == 0
