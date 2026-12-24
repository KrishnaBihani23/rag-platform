"""Part 0.3: several tasks in a row survive on a REAL worker (not eager mode).

run_in_tenant_session used to reuse the process-wide async engine inside a fresh
asyncio.run() per task. The engine's pool caches connections bound to the loop
that opened them, so the SECOND task in a worker process died with "attached to a
different loop". One task passing proves nothing - this runs three back to back
through Redis and a real worker process.

Requires the `worker` service to be up; `make test` / `./dev.ps1 test` start it.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.workers.celery_app import celery_app
from app.workers.tasks.system import tenant_ping

_WORKER_WAIT_SECONDS = 15
_TASK_TIMEOUT_SECONDS = 30


@pytest.fixture(scope="module")
def live_worker() -> None:
    """Fails loudly (rather than skipping) if no worker is listening: a silently
    skipped integration test is how the loop bug survived in the first place."""
    replies = celery_app.control.ping(timeout=_WORKER_WAIT_SECONDS)
    if not replies:
        pytest.fail(
            "no Celery worker responded to ping - start it with "
            "`docker compose up -d worker` (make test / ./dev.ps1 test do this)"
        )


def test_three_tenant_tasks_in_a_row_all_succeed(live_worker: None) -> None:
    assert not celery_app.conf.task_always_eager, "this test must use the real broker"

    tenant_ids = [uuid4() for _ in range(3)]
    # Dispatched together, then collected in order: each lands on the same worker
    # process pool, which is exactly the condition that broke before.
    results = [tenant_ping.delay(str(tenant_id)) for tenant_id in tenant_ids]

    returned = [result.get(timeout=_TASK_TIMEOUT_SECONDS) for result in results]

    assert returned == [str(tenant_id) for tenant_id in tenant_ids], (
        "each task must report back the tenant id Postgres saw via app_current_tenant(), "
        f"got {returned}"
    )
