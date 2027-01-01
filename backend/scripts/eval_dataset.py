"""Export or import an eval dataset as JSON, so `reset-db` stops destroying work.

    python scripts/eval_dataset.py export --dataset <uuid> --out demo-eval.json
    python scripts/eval_dataset.py import --kb <uuid> --in demo-eval.json

The tenant is taken from EVAL_TENANT_ID, or inferred when there is exactly one,
because `rag_app` sees no rows at all without tenant context - a script that
forgets it finds zero tenants and reports an empty database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.models  # noqa: F401,E402 - imported so every FK target resolves


async def _tenant_id() -> UUID:
    from sqlalchemy import select  # noqa: PLC0415

    from app.core.db import async_session_factory  # noqa: PLC0415
    from app.modules.tenants.models import Tenant  # noqa: PLC0415

    configured = os.environ.get("EVAL_TENANT_ID")
    if configured:
        return UUID(configured)

    # No tenant context yet, so this reads as the owner role via the migration
    # URL's connection - which is why it is a script and not an endpoint.
    async with async_session_factory() as session:
        rows = (await session.execute(select(Tenant.id, Tenant.name))).all()
    if len(rows) == 1:
        return UUID(str(rows[0][0]))
    raise SystemExit(
        f"Found {len(rows)} tenants. Set EVAL_TENANT_ID to the one you mean: "
        + ", ".join(f"{row[1]}={row[0]}" for row in rows)
    )


async def _export(dataset_id: UUID, out: Path) -> None:
    from app.core.tenancy import tenant_session  # noqa: PLC0415
    from app.modules.evaluation.portability import export_dataset  # noqa: PLC0415

    tenant = await _tenant_id()
    async with tenant_session(tenant) as session:
        payload = await export_dataset(session, dataset_id)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    approved = sum(1 for item in payload["items"] if item["approved"])
    print(f"{len(payload['items'])} items ({approved} approved) -> {out}")


async def _import(kb_id: UUID, source: Path, dataset_id: UUID | None, name: str | None) -> None:
    from app.core.tenancy import tenant_session  # noqa: PLC0415
    from app.modules.evaluation.portability import import_dataset  # noqa: PLC0415

    tenant = await _tenant_id()
    payload = json.loads(source.read_text(encoding="utf-8"))
    async with tenant_session(tenant) as session:
        report = await import_dataset(
            session,
            tenant_id=tenant,
            payload=payload,
            kb_id=kb_id,
            dataset_id=dataset_id,
            name=name,
        )
    print(
        f"dataset {report.dataset_id}: {report.created} created, {report.updated} updated, "
        f"{report.skipped} skipped, {report.documents_relinked} re-linked to documents"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    exporter = sub.add_parser("export")
    exporter.add_argument("--dataset", required=True)
    exporter.add_argument("--out", default="eval-dataset.json")

    importer = sub.add_parser("import")
    importer.add_argument("--kb", required=True)
    importer.add_argument("--in", dest="source", required=True)
    importer.add_argument("--dataset", default=None, help="merge into this existing dataset")
    importer.add_argument("--name", default=None)

    args = parser.parse_args()
    if args.command == "export":
        asyncio.run(_export(UUID(args.dataset), Path(args.out)))
    else:
        asyncio.run(
            _import(
                UUID(args.kb),
                Path(args.source),
                UUID(args.dataset) if args.dataset else None,
                args.name,
            )
        )


if __name__ == "__main__":
    main()
