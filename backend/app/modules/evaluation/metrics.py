"""Retrieval and answer metrics. Cheap, deterministic, no model calls.

These are the metrics that can be computed thousands of times for free, which is
what makes them the ones to tune against. The LLM-judged metrics in judge.py cost
money per item and are reserved for the questions the cheap metrics cannot answer
("is this answer actually grounded in what we gave it?").

Everything retrieval-related is computed TWICE - once on the fused list and once
on the reranked list. That pairing is the point: the reranker costs over a second
per answer, and the only honest way to decide whether it earns that is to measure
the same questions with and without it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from app.modules.evaluation.matching import relevant_positions

# The k values reported. hit@1 is what a one-source answer depends on; hit@5 is
# what the context window actually receives.
HIT_KS = (1, 3, 5)
MRR_K = 10
NDCG_K = 5


@dataclass
class RetrievalMetrics:
    """One ranked list, scored against one question's ground truth."""

    hit_at_1: float = 0.0
    hit_at_3: float = 0.0
    hit_at_5: float = 0.0
    mrr_at_10: float = 0.0
    ndcg_at_5: float = 0.0
    # 1-based position of the first relevant chunk; None when there is none.
    hit_rank: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "hit@1": self.hit_at_1,
            "hit@3": self.hit_at_3,
            "hit@5": self.hit_at_5,
            "mrr@10": self.mrr_at_10,
            "ndcg@5": self.ndcg_at_5,
            "hit_rank": self.hit_rank,
        }


def score_ranking(quote: str, texts: list[str]) -> RetrievalMetrics:
    """Scores one ranked list of chunk texts against one supporting quote."""
    positions = relevant_positions(quote, texts)
    if not positions:
        return RetrievalMetrics()

    first = positions[0]
    return RetrievalMetrics(
        hit_at_1=1.0 if first <= 1 else 0.0,
        hit_at_3=1.0 if first <= 3 else 0.0,
        hit_at_5=1.0 if first <= 5 else 0.0,
        # Reciprocal rank of the FIRST relevant result, zero past k.
        mrr_at_10=(1.0 / first) if first <= MRR_K else 0.0,
        ndcg_at_5=_ndcg(positions, NDCG_K),
        hit_rank=first,
    )


def _ndcg(positions: list[int], k: int) -> float:
    """Binary-relevance NDCG@k.

    DCG = sum of 1/log2(position + 1) over relevant positions within k.

    The ideal ranking is those same relevant chunks moved to the top, so IDCG is
    computed from how many relevant chunks the list contained - not from how many
    exist in the corpus, which is unknowable here. That makes this "NDCG over the
    retrieved set": it answers "were the relevant ones ranked well?" rather than
    "were they all found?", and recall is what hit@k is for.
    """
    within = [p for p in positions if p <= k]
    if not within:
        return 0.0
    dcg = sum(1.0 / math.log2(p + 1) for p in within)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(positions), k) + 1))
    return dcg / ideal if ideal else 0.0


# --- deterministic answer checks -------------------------------------------

# Numbers as they appear in an answer: 45000, 45,000, 8, 2026, 15000.
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
# Markers like [1] or [1, 2].
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def numbers_in(text: str) -> list[str]:
    """Every number, normalised so that "45,000" and "45000" are the same.

    Trailing ".0" is stripped for the same reason: a model writing "8.0 months"
    where the reference says "8 months" has not got the fact wrong.
    """
    found = []
    for raw in _NUMBER_RE.findall(text or ""):
        cleaned = raw.replace(",", "")
        if cleaned.endswith(".0"):
            cleaned = cleaned[:-2]
        cleaned = cleaned.lstrip("0") or "0"
        found.append(cleaned)
    return found


@dataclass
class NumericCheck:
    expected: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.missing

    @property
    def applicable(self) -> bool:
        """False when the reference answer contains no numbers to check."""
        return bool(self.expected)


def numeric_fact_check(reference_answer: str, answer: str) -> NumericCheck:
    """Every number in the reference must appear in the answer.

    This is the cheapest test that catches the failure that matters most for this
    product. A fee, a duration or a deadline that is confidently wrong does real
    damage to a prospective student, and no amount of fluent prose compensates.
    An LLM judge will often call "about 45,000" a correct rendering of 45000;
    this will not.

    One-directional on purpose: extra numbers in the answer are not failures,
    because a correct answer may add an instalment count or a phone extension the
    short reference answer omitted.
    """
    expected = numbers_in(reference_answer)
    if not expected:
        return NumericCheck()
    present = set(numbers_in(answer))
    return NumericCheck(
        expected=expected,
        missing=[number for number in expected if number not in present],
    )


def citation_count(answer: str) -> int:
    """How many distinct sources the answer points at.

    Counted from the text rather than from the stored citation list, because the
    eval needs to score an answer string even when it did not come from our own
    pipeline - a judge calibration export, for instance.
    """
    numbers: set[int] = set()
    for match in _CITATION_RE.finditer(answer or ""):
        for part in match.group(1).split(","):
            try:
                numbers.add(int(part.strip()))
            except ValueError:
                continue
    return len(numbers)


def is_refusal(answer_status: str | None, answer: str, fallback: str) -> bool:
    """Whether the bot declined to answer.

    Either the pipeline said so, or the text is the configured fallback. Both are
    checked because the status is what the code decided and the text is what the
    user saw, and a mismatch between them is itself a bug worth catching.
    """
    if answer_status in {"no_info", "error"}:
        return True
    normalised = re.sub(r"[^a-z ]", "", (answer or "").lower()).strip()
    expected = re.sub(r"[^a-z ]", "", (fallback or "").lower()).strip()
    return bool(expected) and normalised.startswith(expected[:40])


@dataclass
class Aggregate:
    """Mean of a metric over a set of results, with the count behind it."""

    total: float = 0.0
    count: int = 0

    def add(self, value: float) -> None:
        self.total += value
        self.count += 1

    @property
    def mean(self) -> float | None:
        return (self.total / self.count) if self.count else None


def percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile. None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]
