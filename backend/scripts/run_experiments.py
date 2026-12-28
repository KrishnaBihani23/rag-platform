"""Day 14's tuning sweep: one variable at a time, against one approved dataset.

Runs in-process rather than through Celery so that progress, cost and failures
are visible as they happen, and so the BUDGET CAP can actually stop the sweep -
a fire-and-forget queue cannot be called back.

    python scripts/run_experiments.py --dataset <uuid> --only E0,E1
    python scripts/run_experiments.py --dataset <uuid> --budget 100

E0 is judged; E1-E6 are not. The judge is four model calls per item and the
dominant cost of a run, and a sweep that changes retrieval does not need it on
every arm - the winner gets a second judged run to confirm quality held.

E5 and E6 need the knowledge base re-indexed under a new index_version, which
this script does NOT do: a re-index is a deliberate, slow, destructive-ish
operation and belongs in reindex_demo.py, run between the arms.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

# Run as `python scripts/<name>.py` from the image's /app workdir, sys.path[0] is
# /app/scripts and the `app` package is not importable. Put the project root
# first so it is.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# label -> (description, config overrides)
EXPERIMENTS: dict[str, tuple[str, dict[str, Any]]] = {
    "E0": ("baseline, judged", {"eval_judge_enabled": True}),
    "E1": ("rerank depth 20", {"rerank_depth": 20, "eval_judge_enabled": False}),
    "E2": ("rerank depth 15", {"rerank_depth": 15, "eval_judge_enabled": False}),
    "E3": ("no reranking", {"reranker": "noop", "eval_judge_enabled": False}),
    "E4": ("context k = 3", {"rag_context_k": 3, "eval_judge_enabled": False}),
    # E5 and E6 are the same code path; what changes is the index they run
    # against, which reindex_demo.py prepares.
    "E5": ("contextual_header off (re-indexed)", {"eval_judge_enabled": False}),
    "E6": ("chunk_target_tokens 300 (re-indexed)", {"eval_judge_enabled": False}),
    # The confirmation run: the winning configuration, judged, on the SAME corpus
    # E0 used - so faithfulness and relevancy are comparable with the baseline
    # rather than with an arm that had the judge switched off.
    "FINAL": ("winning config, judged", {"reranker": "noop", "eval_judge_enabled": True}),
}


async def _tenant_id() -> UUID:
    from sqlalchemy import select

    from app.core.db import async_session_factory
    from app.modules.tenants.models import Membership

    explicit = os.environ.get("EVAL_TENANT_ID")
    if explicit:
        return UUID(explicit)
    async with async_session_factory() as session:
        ids = (await session.execute(select(Membership.tenant_id).distinct())).scalars().all()
    unique = sorted({str(i) for i in ids})
    if len(unique) != 1:
        raise SystemExit(f"found {len(unique)} tenants; set EVAL_TENANT_ID")
    return UUID(unique[0])


async def run_one(
    tenant_id: UUID, dataset_id: UUID, label: str, description: str, overrides: dict[str, Any]
) -> dict[str, Any]:
    """One arm. Returns the run's metrics."""
    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.evaluation.judge import get_judge
    from app.modules.evaluation.models import EvalRun
    from app.modules.evaluation.runner import run_evaluation
    from app.modules.generation.llm import get_llm
    from app.modules.ingestion.embedding import get_embedder
    from app.modules.retrieval.rerank import get_reranker

    async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
        run = EvalRun(
            tenant_id=tenant_id,
            dataset_id=dataset_id,
            label=f"{label} - {description}",
            config={"overrides": overrides},
            git_sha=os.environ.get("GIT_SHA"),
            status="queued",
            started_at=datetime.now(UTC),
        )
        session.add(run)
        await session.flush()
        run_id = run.id

    embedder = get_embedder()
    metrics = await run_evaluation(
        async_session_factory,
        tenant_id=tenant_id,
        run_id=run_id,
        embedder=embedder,
        # run_evaluation re-resolves this inside the arm's config override when
        # the arm changes `reranker`, so E3 really does run without one.
        reranker=get_reranker(),
        llm=get_llm(),
        judge=get_judge(embedder),
        approved_only=True,
    )
    metrics["_run_id"] = str(run_id)
    metrics["_label"] = label
    metrics["_description"] = description
    metrics["_overrides"] = overrides
    return metrics


def _row(label: str, description: str, metrics: dict[str, Any]) -> str:
    def value(name: str, digits: int = 3) -> str:
        raw = metrics.get(name)
        return f"{raw:.{digits}f}" if isinstance(raw, int | float) else "-"

    latency = metrics.get("latency") or {}
    first = latency.get("first_token_ms_p50")
    return (
        f"{label:<3} {description:<36} "
        f"{value('fused.hit@5'):>6} {value('reranked.hit@5'):>6} "
        f"{value('reranked.mrr@10'):>6} {value('faithfulness'):>6} "
        f"{value('answer_relevancy'):>6} {value('correct_refusal'):>6} "
        f"{value('numeric_fact_check'):>6} {value('citation_rate'):>6} "
        f"{int(first) if isinstance(first, int | float) else '-':>7} "
        f"{float(metrics.get('cost_inr') or 0):>7.3f}"
    )


HEADER = (
    f"{'ID':<3} {'experiment':<36} {'fus@5':>6} {'rer@5':>6} {'MRR':>6} {'faith':>6} "
    f"{'relev':>6} {'refuse':>6} {'numer':>6} {'cite':>6} {'ft_p50':>7} {'INR':>7}"
)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--only", default="", help="comma-separated labels, e.g. E0,E1")
    parser.add_argument("--label-suffix", default="")
    parser.add_argument(
        "--budget",
        type=float,
        default=100.0,
        help="stop before starting an arm once this much has been spent (INR)",
    )
    parser.add_argument("--out", default="/demo-data/experiments.json")
    args = parser.parse_args()

    wanted = [name.strip() for name in args.only.split(",") if name.strip()] or list(EXPERIMENTS)
    unknown = [name for name in wanted if name not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"unknown experiments: {unknown}")

    tenant_id = await _tenant_id()
    dataset_id = UUID(args.dataset)

    out_path = Path(args.out)
    previous: list[dict[str, Any]] = []
    if out_path.exists():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
    spent = sum(float(entry.get("cost_inr") or 0) for entry in previous)

    print(HEADER)
    print("-" * len(HEADER))
    for entry in previous:
        print(_row(entry.get("_label", "?"), entry.get("_description", ""), entry))

    results = list(previous)
    for label in wanted:
        description, overrides = EXPERIMENTS[label]
        if args.label_suffix:
            description = f"{description} {args.label_suffix}"

        if spent >= args.budget:
            print(
                f"\nBUDGET CAP REACHED: Rs {spent:.2f} of Rs {args.budget:.2f} spent; "
                f"stopping before {label}."
            )
            break

        metrics = await run_one(tenant_id, dataset_id, label, description, overrides)
        results.append(metrics)
        spent += float(metrics.get("cost_inr") or 0)
        print(_row(label, description, metrics))
        out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    print(f"\ntotal spent across recorded arms: Rs {spent:.3f}")
    print(f"results written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
