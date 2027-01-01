"""Recalibrating a knowledge base's relevance thresholds, off the request path.

Calibration generates about fifteen questions with the model and then runs one
retrieval per question - roughly seventy embeddings and a dozen completions. That
is a minute of work and real money, so it never happens inside a request, and it
never happens more than once an hour per knowledge base however many sources
finish at once.

The debounce is checked HERE rather than by the caller, so every trigger - a
finished crawl, a finished upload, the Recalibrate button - gets it for free and
none of them can forget.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select

from app.core.tenancy import run_async_blocking, task_engine_session, tenant_session
from app.modules.ingestion.models import KnowledgeBase
from app.modules.retrieval.calibration import due_for_recalibration, run_calibration
from app.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)


async def _calibrate(tenant_id: UUID, kb_id: UUID, *, force: bool) -> dict[str, Any]:
    async with task_engine_session() as factory:
        if not force:
            async with tenant_session(tenant_id, session_factory=factory) as session:
                config = await session.scalar(
                    select(KnowledgeBase.pipeline_config).where(KnowledgeBase.id == kb_id)
                )
            if not due_for_recalibration(dict(config) if isinstance(config, dict) else None):
                logger.info("calibration_debounced", kb_id=str(kb_id))
                return {"status": "debounced"}

        report = await run_calibration(
            factory,
            tenant_id=tenant_id,
            kb_id=kb_id,
            source="manual" if force else "auto",
        )
    if report is None:
        return {"status": "skipped"}
    return {"status": "calibrated", **report.as_dict()}


@celery_app.task(name="calibration.recalibrate", queue="crawl")  # type: ignore[misc]
def recalibrate(tenant_id: str, kb_id: str, force: bool = False) -> dict[str, Any]:
    """Recalibrates one knowledge base's gate threshold and hard floor."""
    try:
        return run_async_blocking(lambda: _calibrate(UUID(tenant_id), UUID(kb_id), force=force))
    except Exception:  # noqa: BLE001 - a failed calibration keeps the old numbers
        logger.exception("calibration_failed", tenant_id=tenant_id, kb_id=kb_id)
        return {"status": "failed"}
