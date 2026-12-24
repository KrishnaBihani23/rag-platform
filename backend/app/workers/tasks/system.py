"""System-level tasks: used to verify the worker is alive and wired up correctly."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.tenancy import run_in_tenant_session
from app.workers.celery_app import celery_app


@celery_app.task(name="system.ping")  # type: ignore[misc]
def ping() -> str:
    """Trivial liveness task for the Celery worker."""
    return "pong"


@celery_app.task(name="system.tenant_ping")  # type: ignore[misc]
def tenant_ping(tenant_id: str) -> str:
    """Liveness task that actually touches Postgres inside a tenant_session.

    Returns the tenant id Postgres itself reports via app_current_tenant(), so a
    passing result proves the RLS context was applied on the worker's own
    connection. Read-only on purpose: its real job is to prove that running
    several tasks back to back does not hit the "attached to a different loop"
    failure that a process-wide pooled engine would cause (see
    run_in_tenant_session).
    """

    async def _work(session: AsyncSession) -> str:
        current = await session.scalar(text("SELECT app_current_tenant()"))
        return str(current)

    return run_in_tenant_session(UUID(tenant_id), _work)
