"""Runs the demo dataset and compares it with the committed baseline.

Exit code 0 when the gate passes, 1 when it fails. Intended to be run by hand
before a deploy that changes retrieval or generation - NOT in ordinary CI, because
every run spends real money with the model provider and a gate that bankrupts the
project will be switched off within a week.

Usage:
    python scripts/eval_gate.py --dataset <uuid> [--label "pre-deploy"]
    python scripts/eval_gate.py --run <uuid>          # score an existing run
    python scripts/eval_gate.py --save-baseline --run <uuid>

The baseline lives at eval/baseline.json and IS committed. That is the point: a
threshold nobody can see is a threshold nobody trusts, and a baseline that lives
in someone's database cannot be reviewed alongside the change that moved it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

# Run as `python scripts/<name>.py` from the image's /app workdir, sys.path[0] is
# /app/scripts and the `app` package is not importable. Put the project root
# first so it is.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# backend/eval/baseline.json. Under the backend rather than the repository root
# because that is what the container has mounted - the root is not available
# inside the image, so a root-relative path silently wrote to a directory that
# vanished with the container.
BASELINE_PATH = Path(__file__).resolve().parents[1] / "eval" / "baseline.json"


def _load_baseline() -> dict[str, Any]:
    if not BASELINE_PATH.exists():
        return {}
    return dict(json.loads(BASELINE_PATH.read_text(encoding="utf-8")))


def _save_baseline(metrics: dict[str, Any], config: dict[str, Any], run_id: str) -> None:
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "config": config,
                "metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


async def _resolve_tenant() -> UUID:
    """The tenant to evaluate.

    EVAL_TENANT_ID when set, otherwise the only tenant - which is the normal case
    on a development database and saves passing a uuid on every invocation.
    """
    from sqlalchemy import select

    from app.core.db import async_session_factory

    explicit = os.environ.get("EVAL_TENANT_ID")
    if explicit:
        return UUID(explicit)

    # `tenants` is behind RLS, so this reads it as the migration role would not;
    # app_users is global and carries no policy, and the tenant is reachable from
    # a membership. Simpler: ask for distinct tenant ids on memberships.
    from app.modules.tenants.models import Membership

    async with async_session_factory() as session:
        ids = (await session.execute(select(Membership.tenant_id).distinct())).scalars().all()
    unique = sorted({str(i) for i in ids})
    if len(unique) != 1:
        raise SystemExit(f"found {len(unique)} tenants; set EVAL_TENANT_ID to choose one")
    return UUID(unique[0])


async def _run_eval(dataset_id: UUID, label: str) -> UUID:
    """Starts a run in-process and waits for it. Returns the run id."""
    from datetime import UTC, datetime

    import app.models  # noqa: F401 - registers every table so foreign keys resolve
    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.evaluation.judge import get_judge
    from app.modules.evaluation.models import EvalRun
    from app.modules.evaluation.runner import run_evaluation
    from app.modules.generation.llm import get_llm
    from app.modules.ingestion.embedding import get_embedder
    from app.modules.retrieval.rerank import get_reranker

    tenant_id = await _resolve_tenant()

    async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
        run = EvalRun(
            tenant_id=tenant_id,
            dataset_id=dataset_id,
            label=label,
            config={"overrides": {}},
            git_sha=os.environ.get("GIT_SHA"),
            status="queued",
            started_at=datetime.now(UTC),
        )
        session.add(run)
        await session.flush()
        run_id = run.id

    embedder = get_embedder()
    await run_evaluation(
        async_session_factory,
        tenant_id=tenant_id,
        run_id=run_id,
        embedder=embedder,
        reranker=get_reranker(),
        llm=get_llm(),
        judge=get_judge(embedder),
        approved_only=True,
    )
    return run_id


async def _load_run(run_id: UUID) -> tuple[dict[str, Any], dict[str, Any]]:
    from sqlalchemy import select

    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.evaluation.models import EvalRun

    tenant_id = await _resolve_tenant()
    async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
        run = await session.scalar(select(EvalRun).where(EvalRun.id == run_id))
        if run is None:
            raise SystemExit(f"run {run_id} not found")
        return dict(run.metrics), dict(run.config)


def _report(report: Any, baseline: dict[str, Any], metrics: dict[str, Any]) -> None:
    print()
    print("=" * 68)
    print("REGRESSION GATE")
    print("=" * 68)

    for name in sorted(set(baseline) | set(metrics)):
        before, after = baseline.get(name), metrics.get(name)
        if not isinstance(after, int | float) or isinstance(after, bool):
            continue
        if isinstance(before, int | float):
            delta = float(after) - float(before)
            print(f"  {name:<34} {before:>8.3f} -> {after:>8.3f}  ({delta:+.3f})")
        else:
            print(f"  {name:<34} {'  (new)':>8} -> {after:>8.3f}")

    if report.missing:
        print()
        print("  NOT CHECKED (the run did not report these):")
        for name in report.missing:
            print(f"    - {name}")

    print()
    if report.passed:
        print("  PASS")
    else:
        print("  FAIL")
        for failure in report.failures:
            print(
                f"    {failure.metric}: {failure.baseline} -> {failure.current} "
                f"(limit {failure.limit}) - {failure.reason}"
            )
    print()


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="dataset id to run")
    parser.add_argument("--run", help="an existing run id to score instead")
    parser.add_argument("--label", default="gate")
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="write this run's metrics to eval/baseline.json",
    )
    args = parser.parse_args()

    from app.modules.evaluation.compare import check_gate

    if args.run:
        run_id = UUID(args.run)
        metrics, config = await _load_run(run_id)
    elif args.dataset:
        run_id = await _run_eval(UUID(args.dataset), args.label)
        metrics, config = await _load_run(run_id)
    else:
        parser.error("one of --dataset or --run is required")
        return 2

    baseline_file = _load_baseline()
    baseline = dict(baseline_file.get("metrics") or {})

    if args.save_baseline:
        _save_baseline(metrics, config, str(run_id))
        print(f"baseline written to {BASELINE_PATH}")
        return 0

    report = check_gate(baseline, metrics)
    _report(report, baseline, metrics)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
