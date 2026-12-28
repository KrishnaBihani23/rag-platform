"""Re-indexes the demo knowledge base under a new index_version.

E5 (contextual_header off) and E6 (chunk_target_tokens 300) change how chunks are
BUILT, so they cannot be evaluated by overriding a setting at query time - the
corpus itself has to be rebuilt. That is what the index_version column is for:
new chunks are written at version N+1 while version N keeps serving, and
active_index_version is flipped once the rebuild is complete.

    python scripts/reindex_demo.py --set contextual_header=false
    python scripts/reindex_demo.py --restore

`--restore` puts pipeline_config and active_index_version back to what they were,
which is how an experiment is undone without a reload.

The old version's chunks are left in place. They cost a little storage and are
invisible to retrieval (every query filters on index_version), and keeping them
means --restore is instant rather than another rebuild.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

API = os.environ.get("DEMO_API_URL", "http://api:8000")
EMAIL = os.environ.get("DEMO_EMAIL", "owner@demotechacademy.example")
PASSWORD = os.environ.get("DEMO_PASSWORD", "demo-password-9f3k")
ORIGIN = os.environ.get("DASHBOARD_ORIGIN", "http://localhost:5173")
# Where the pre-experiment state is parked, so --restore needs no arguments.
STATE_PATH = Path(os.environ.get("REINDEX_STATE", "/demo-data/.reindex-state.json"))


def _parse_value(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        return raw


async def _kb_row(tenant_id: UUID) -> Any:
    from sqlalchemy import select

    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.ingestion.models import KnowledgeBase

    async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
        return await session.scalar(select(KnowledgeBase))


async def _set_config(
    tenant_id: UUID, changes: dict[str, Any], bump: bool
) -> tuple[dict[str, Any], int]:
    """Applies config changes and optionally bumps the active index version.

    Returns the PREVIOUS (pipeline_config, active_index_version).
    """
    from sqlalchemy import select, update

    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.ingestion.models import KnowledgeBase

    async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
        kb = await session.scalar(select(KnowledgeBase))
        if kb is None:
            raise SystemExit("no knowledge base found")
        before_config = dict(kb.pipeline_config or {})
        before_version = kb.active_index_version

        after_config = {**before_config, **changes}
        after_version = before_version + 1 if bump else before_version
        await session.execute(
            update(KnowledgeBase)
            .where(KnowledgeBase.id == kb.id)
            .values(pipeline_config=after_config, active_index_version=after_version)
        )
    print(f"pipeline_config: {before_config} -> {after_config}")
    print(f"active_index_version: {before_version} -> {after_version}")

    if bump:
        # The new version must start EMPTY. Experiments reuse version numbers -
        # restore puts it back to N, and the next experiment bumps to N+1 again -
        # so without this the second rebuild would be mixed in with the first
        # one's chunks and every metric after it would be measured against a
        # corpus that is two experiments at once.
        from sqlalchemy import delete

        from app.modules.ingestion.models import Chunk

        async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
            result = await session.execute(
                delete(Chunk).where(Chunk.index_version == after_version)
            )
            if result.rowcount:
                print(f"cleared {result.rowcount} stale chunks at v{after_version}")

    return before_config, before_version


async def _rebuild(client: httpx.AsyncClient, tenant_id: UUID, kb_id: str) -> None:
    """Re-ingests everything so the new version has a full corpus.

    Files are re-processed from storage by queueing the ingestion task directly -
    there is no reprocess endpoint, and adding one for a tuning script would be
    API surface nobody asked for. The website is re-crawled through its own
    endpoint, because the build phase works from the crawl's extracted blocks
    rather than from stored HTML.
    """
    from sqlalchemy import select

    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.ingestion.models import Document, IngestionJob
    from app.workers.tasks.ingestion import process_document

    queued: list[tuple[str, str]] = []
    async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
        documents = (
            (
                await session.execute(
                    select(Document).where(
                        Document.kb_id == UUID(kb_id),
                        Document.deleted_at.is_(None),
                        Document.canonical_url.is_(None),
                    )
                )
            )
            .scalars()
            .all()
        )
        for document in documents:
            job = IngestionJob(
                tenant_id=tenant_id,
                source_id=document.source_id,
                document_id=document.id,
                type="reindex",
                status="queued",
            )
            session.add(job)
            await session.flush()
            queued.append((str(document.id), str(job.id)))

    print(f"re-processing {len(queued)} file documents")
    for document_id, job_id in queued:
        process_document.delay(str(tenant_id), document_id, job_id)

    sources = (
        await client.get(
            f"{API}/api/v1/knowledge-bases/{kb_id}/sources", headers={"Origin": ORIGIN}
        )
    ).json()
    for source in sources:
        if source.get("type") == "website":
            response = await client.post(
                f"{API}/api/v1/sources/{source['id']}/recrawl", headers={"Origin": ORIGIN}
            )
            print(f"  recrawl: {response.status_code}")


async def _wait_for_chunks(tenant_id: UUID, version: int, timeout_s: int = 900) -> int:
    """Polls until the chunk count at `version` stops growing."""
    from sqlalchemy import func, select

    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.ingestion.models import Chunk

    started = time.monotonic()
    last = -1
    stable_for = 0
    while time.monotonic() - started < timeout_s:
        async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
            count = await session.scalar(
                select(func.count(Chunk.id)).where(Chunk.index_version == version)
            )
        count = int(count or 0)
        if count == last and count > 0:
            stable_for += 1
            # Three quiet polls in a row: ingestion is asynchronous and a gap
            # between two documents is not the end of the rebuild.
            if stable_for >= 3:
                return count
        else:
            stable_for = 0
        last = count
        print(f"  chunks at v{version}: {count}")
        await asyncio.sleep(10)
    return last


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a pipeline_config change, e.g. contextual_header=false",
    )
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    tenant_id = UUID(os.environ["EVAL_TENANT_ID"])

    if args.restore:
        if not STATE_PATH.exists():
            raise SystemExit(f"no saved state at {STATE_PATH}")
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        from sqlalchemy import select, update

        from app.core.db import async_session_factory
        from app.core.tenancy import tenant_session
        from app.modules.ingestion.models import KnowledgeBase

        async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
            kb = await session.scalar(select(KnowledgeBase))
            assert kb is not None
            await session.execute(
                update(KnowledgeBase)
                .where(KnowledgeBase.id == kb.id)
                .values(
                    pipeline_config=state["pipeline_config"],
                    active_index_version=state["active_index_version"],
                )
            )
        print(
            f"restored pipeline_config={state['pipeline_config']} "
            f"active_index_version={state['active_index_version']}"
        )
        STATE_PATH.unlink()
        return 0

    if not args.set:
        parser.error("--set is required unless --restore is given")

    changes = {}
    for item in args.set:
        key, _, raw = item.partition("=")
        changes[key.strip()] = _parse_value(raw)

    before_config, before_version = await _set_config(tenant_id, changes, bump=True)
    if not STATE_PATH.exists():
        STATE_PATH.write_text(
            json.dumps(
                {"pipeline_config": before_config, "active_index_version": before_version},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"previous state saved to {STATE_PATH}")

    kb = await _kb_row(tenant_id)
    async with httpx.AsyncClient(timeout=120.0) as client:
        login = await client.post(
            f"{API}/api/v1/auth/login",
            json={"email": EMAIL, "password": PASSWORD},
            headers={"Origin": ORIGIN},
        )
        login.raise_for_status()
        await _rebuild(client, tenant_id, str(kb.id))

    if args.no_wait:
        return 0

    count = await _wait_for_chunks(tenant_id, before_version + 1)
    print(f"rebuild complete: {count} chunks at v{before_version + 1}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
