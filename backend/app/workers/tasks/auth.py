"""Periodic auth housekeeping.

Not yet on a schedule - Celery beat comes later. Until then this is invoked by
hand (or by a test); the task exists now so the schedule has something to point
at and so the cleanup logic is exercised by CI.
"""

from __future__ import annotations

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.tenancy import run_in_global_session
from app.modules.auth.cleanup import CleanupResult, cleanup_expired_auth_rows
from app.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)


@celery_app.task(name="auth.cleanup_expired")  # type: ignore[misc]
def cleanup_expired() -> dict[str, int]:
    """Deletes long-dead sessions and spent verification tokens."""

    async def _work(session: AsyncSession) -> CleanupResult:
        return await cleanup_expired_auth_rows(session)

    result = run_in_global_session(_work)
    logger.info(
        "auth_cleanup_expired",
        sessions_deleted=result.sessions_deleted,
        verification_tokens_deleted=result.verification_tokens_deleted,
    )
    return {
        "sessions_deleted": result.sessions_deleted,
        "verification_tokens_deleted": result.verification_tokens_deleted,
    }
