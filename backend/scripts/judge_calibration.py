"""Checking the judge against a human.

A judged metric is only worth having if the judge agrees with a person. Nothing
in the pipeline verifies that, and a judge quietly drifting - after a model
change, a prompt edit, or a provider silently swapping a checkpoint - would move
every faithfulness number without anything appearing to break.

So: export 20 random results as CSV with a blank column for a human label, let
someone fill it in, read it back, and report agreement.

    python scripts/judge_calibration.py export --run <uuid> --out calibration.csv
    # ... fill in the `my_label` column with: correct | partly | wrong
    python scripts/judge_calibration.py report --in calibration.csv

The CSV carries the question, the answer, the reference, the contexts and the
judge's scores, so the person labelling has exactly what the judge had. 20 rows
because that is about what somebody will actually read carefully; a hundred rows
get skimmed, and a skimmed label is worse than none.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import random
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

# Run as `python scripts/<name>.py` from the image's /app workdir, sys.path[0] is
# /app/scripts and the `app` package is not importable. Put the project root
# first so it is.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SAMPLE_SIZE = 20
LABELS = ("correct", "partly", "wrong")

# How a human label maps onto a faithfulness score, for agreement scoring. A
# "partly" is deliberately a band rather than a point: the question is whether the
# judge is in the right region, not whether it matched a number nobody can
# produce reliably.
_BANDS: dict[str, tuple[float, float]] = {
    "correct": (0.8, 1.0),
    "partly": (0.4, 0.8),
    "wrong": (0.0, 0.4),
}

FIELDNAMES = (
    "item_id",
    "kind",
    "language",
    "question",
    "reference_answer",
    "answer",
    "contexts",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "numeric_fact_check",
    "my_label",
)


async def _export(run_id: UUID, out_path: Path, seed: int | None) -> int:
    from sqlalchemy import select

    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.evaluation.models import EvalItem, EvalResult, EvalRun
    from app.modules.tenants.models import Membership

    # memberships is behind RLS, so a query with no tenant context returns
    # nothing - which is why the tenant is named explicitly rather than
    # discovered.
    explicit = os.environ.get("EVAL_TENANT_ID")
    if explicit:
        tenant_ids = [UUID(explicit)]
    else:
        async with async_session_factory() as session:
            tenant_ids = list(
                (await session.execute(select(Membership.tenant_id).distinct())).scalars().all()
            )
    if not tenant_ids:
        raise SystemExit("no tenants found; set EVAL_TENANT_ID")

    rows: list[dict[str, Any]] = []
    for tenant_id in {str(t) for t in tenant_ids}:
        async with tenant_session(
            UUID(tenant_id), session_factory=async_session_factory
        ) as session:
            run = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
            if run is None:
                continue
            records = (
                await session.execute(
                    select(EvalResult, EvalItem)
                    .join(EvalItem, EvalItem.id == EvalResult.item_id)
                    .where(EvalResult.run_id == run_id)
                )
            ).all()
            for result, item in records:
                metrics = result.metrics or {}
                rows.append(
                    {
                        "item_id": str(item.id),
                        "kind": item.kind,
                        "language": item.language,
                        "question": item.question,
                        "reference_answer": item.reference_answer or "",
                        "answer": result.answer or "",
                        # The chunk ids that were in context; the text itself
                        # would make the CSV unreadable in a spreadsheet.
                        "contexts": " | ".join(
                            str(entry.get("heading_path") or entry.get("chunk_id"))
                            for entry in (result.retrieved or [])
                            if entry.get("reranked_rank")
                        ),
                        "faithfulness": metrics.get("faithfulness"),
                        "answer_relevancy": metrics.get("answer_relevancy"),
                        "context_precision": metrics.get("context_precision"),
                        "context_recall": metrics.get("context_recall"),
                        "numeric_fact_check": metrics.get("numeric_fact_check"),
                        "my_label": "",
                    }
                )
            break

    if not rows:
        raise SystemExit(f"run {run_id} has no results")

    chooser = random.Random(seed)
    sample = chooser.sample(rows, min(SAMPLE_SIZE, len(rows)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDNAMES))
        writer.writeheader()
        writer.writerows(sample)

    print(f"wrote {len(sample)} rows to {out_path}")
    print(f"fill in `my_label` with one of: {', '.join(LABELS)}")
    return 0


def _report(in_path: Path) -> int:
    with in_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    labelled = [r for r in rows if (r.get("my_label") or "").strip().lower() in LABELS]
    if not labelled:
        raise SystemExit(f"no rows have a `my_label` of {LABELS}; fill the column in first")

    agreed = 0
    disagreements: list[tuple[str, str, float]] = []
    skipped = 0

    for row in labelled:
        label = (row["my_label"] or "").strip().lower()
        raw = (row.get("faithfulness") or "").strip()
        if not raw:
            skipped += 1
            continue
        score = float(raw)
        low, high = _BANDS[label]
        # Upper bound inclusive only at the top band, so 0.8 counts as correct
        # rather than falling between two bands.
        if low <= score <= high if high == 1.0 else low <= score < high:
            agreed += 1
        else:
            disagreements.append((row.get("question", "")[:70], label, score))

    scored = len(labelled) - skipped
    print()
    print("=" * 68)
    print("JUDGE CALIBRATION")
    print("=" * 68)
    print(f"  labelled rows      : {len(labelled)}")
    print(f"  with a judge score : {scored}")
    if scored:
        print(f"  agreement          : {agreed}/{scored} ({100 * agreed / scored:.0f}%)")
    if skipped:
        print(f"  skipped (no score) : {skipped}")

    if disagreements:
        print()
        print("  WHERE THE JUDGE AND THE HUMAN DISAGREE:")
        for question, label, score in disagreements:
            print(f"    human={label:<8} judge={score:.2f}  {question}")
    print()
    print("  A judge agreeing below about 80% should not be used to gate a")
    print("  deploy: tune its prompt, or raise the bar for what counts as a")
    print("  regression, before trusting the number.")
    print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    exporter = sub.add_parser("export", help="write a CSV of 20 random results")
    exporter.add_argument("--run", required=True)
    exporter.add_argument("--out", default="calibration.csv")
    exporter.add_argument("--seed", type=int, default=None)

    reporter = sub.add_parser("report", help="read a filled-in CSV back")
    reporter.add_argument("--in", dest="in_path", default="calibration.csv")

    args = parser.parse_args()

    if args.command == "export":
        return asyncio.run(_export(UUID(args.run), Path(args.out), args.seed))
    return _report(Path(args.in_path))


if __name__ == "__main__":
    sys.exit(main())
