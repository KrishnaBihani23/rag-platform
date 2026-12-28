"""Comparing two runs, and the gate that refuses a deploy.

A metric delta on its own is not actionable. "hit@5 went from 0.82 to 0.79" could
be three questions that regressed or thirty that moved a little, and the fix is
different in each case - so the comparison also names the ITEMS that changed
verdict. That per-item list is what makes a tuning decision reviewable instead of
a matter of taste.

The gate encodes the decision rule from day 14 as something a script can fail on.
It is not run in ordinary CI, because every run spends real money on a provider;
it is run deliberately, before a deploy that changes retrieval or generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID


# What "passed" means for one item, per kind. Used to turn two runs' per-item
# metrics into a regression list.
#
# An answerable item passes when the bot answered AND the reranked list put a
# relevant chunk in the context window. Answering from the wrong sources is not a
# pass, and finding the right source and then refusing is not one either.
# An unanswerable item passes when the bot refused.
def item_passed(metrics: dict[str, Any]) -> bool:
    kind = metrics.get("kind")
    if kind == "unanswerable":
        return bool(metrics.get("correct_refusal"))
    if not metrics.get("answered"):
        return False
    reranked = metrics.get("reranked")
    if isinstance(reranked, dict):
        return bool(reranked.get("hit@5"))
    # No ground truth to check against: answering is all that can be asked.
    return True


@dataclass
class MetricDelta:
    name: str
    before: float | None
    after: float | None

    @property
    def delta(self) -> float | None:
        if self.before is None or self.after is None:
            return None
        return self.after - self.before

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.name,
            "a": self.before,
            "b": self.after,
            "delta": self.delta,
        }


@dataclass
class ItemChange:
    item_id: UUID
    question: str
    a_answer: str = ""
    b_answer: str = ""
    a_status: str | None = None
    b_status: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "item_id": str(self.item_id),
            "question": self.question,
            "a_answer": self.a_answer,
            "b_answer": self.b_answer,
            "a_status": self.a_status,
            "b_status": self.b_status,
        }


@dataclass
class Comparison:
    deltas: list[MetricDelta] = field(default_factory=list)
    regressions: list[ItemChange] = field(default_factory=list)
    improvements: list[ItemChange] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "deltas": [d.as_dict() for d in self.deltas],
            "regressions": [r.as_dict() for r in self.regressions],
            "improvements": [i.as_dict() for i in self.improvements],
            "counts": {
                "regressions": len(self.regressions),
                "improvements": len(self.improvements),
            },
        }


def _numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """The flat float metrics of a run, ignoring the nested count/latency blocks."""
    return {
        name: float(value)
        for name, value in metrics.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def compare_metrics(a: dict[str, Any], b: dict[str, Any]) -> list[MetricDelta]:
    """Every metric either run reported, aligned by name."""
    left = _numeric_metrics(a)
    right = _numeric_metrics(b)
    return [
        MetricDelta(name=name, before=left.get(name), after=right.get(name))
        for name in sorted(set(left) | set(right))
    ]


@dataclass
class ResultRow:
    """The slice of an eval_result the comparison needs."""

    item_id: UUID
    question: str
    answer: str
    answer_status: str | None
    metrics: dict[str, Any]


def compare_runs(
    a: list[ResultRow], b: list[ResultRow], metrics_a: dict[str, Any], metrics_b: dict[str, Any]
) -> Comparison:
    """Metric deltas plus the items whose verdict flipped."""
    comparison = Comparison(deltas=compare_metrics(metrics_a, metrics_b))

    by_item_a = {row.item_id: row for row in a}
    by_item_b = {row.item_id: row for row in b}

    for item_id in by_item_a.keys() & by_item_b.keys():
        left, right = by_item_a[item_id], by_item_b[item_id]
        before, after = item_passed(left.metrics), item_passed(right.metrics)
        if before == after:
            continue
        change = ItemChange(
            item_id=item_id,
            question=left.question,
            a_answer=left.answer,
            b_answer=right.answer,
            a_status=left.answer_status,
            b_status=right.answer_status,
        )
        (comparison.regressions if before else comparison.improvements).append(change)

    comparison.regressions.sort(key=lambda c: c.question)
    comparison.improvements.sort(key=lambda c: c.question)
    return comparison


# --- the regression gate ----------------------------------------------------

# The thresholds from day 14's decision rule, as data rather than as prose.
# Points, not fractions: hit@5 is reported as 0..1 and "5 points" means 0.05.
GATE_RULES: tuple[tuple[str, float, str], ...] = (
    ("reranked.hit@5", 0.05, "retrieval stopped finding the right chunk"),
    ("faithfulness", 0.05, "answers became less grounded in their sources"),
)
# An absolute floor rather than a delta: refusing less than 90% of unanswerable
# questions is unacceptable regardless of what the baseline happened to be.
MIN_REFUSAL_RATE = 0.9


@dataclass
class GateFailure:
    metric: str
    baseline: float | None
    current: float | None
    limit: float
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline": self.baseline,
            "current": self.current,
            "limit": self.limit,
            "reason": self.reason,
        }


@dataclass
class GateReport:
    failures: list[GateFailure] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failures": [f.as_dict() for f in self.failures],
            "checked": self.checked,
            "missing": self.missing,
        }


def check_gate(baseline: dict[str, Any], current: dict[str, Any]) -> GateReport:
    """Whether a run is safe to deploy against the committed baseline.

    A metric the current run did not report is recorded as MISSING rather than
    passed. A gate that silently passes when the thing it measures has
    disappeared is worse than no gate: it is a green light nobody checked.
    """
    report = GateReport()

    for metric, limit, reason in GATE_RULES:
        before = baseline.get(metric)
        after = current.get(metric)
        if not isinstance(after, int | float):
            report.missing.append(metric)
            continue
        report.checked.append(metric)
        if not isinstance(before, int | float):
            # No baseline for this metric yet; nothing to regress against.
            continue
        if float(after) < float(before) - limit:
            report.failures.append(
                GateFailure(
                    metric=metric,
                    baseline=float(before),
                    current=float(after),
                    limit=limit,
                    reason=reason,
                )
            )

    refusal = current.get("correct_refusal")
    if not isinstance(refusal, int | float):
        report.missing.append("correct_refusal")
    else:
        report.checked.append("correct_refusal")
        if float(refusal) < MIN_REFUSAL_RATE:
            report.failures.append(
                GateFailure(
                    metric="correct_refusal",
                    baseline=baseline.get("correct_refusal"),
                    current=float(refusal),
                    limit=MIN_REFUSAL_RATE,
                    reason="the bot started answering questions it has no source for",
                )
            )

    return report
