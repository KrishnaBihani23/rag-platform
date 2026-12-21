"""Liveness and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from app.core.db import check_db_connection
from app.core.redis import check_redis_connection

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe: no external dependencies checked."""
    return {"status": "ok"}


@router.get("/health/ready")
async def health_ready(response: Response) -> dict[str, object]:
    """Readiness probe: checks Postgres (as rag_app) and Redis."""
    db_ok = await check_db_connection()
    redis_ok = await check_redis_connection()

    all_ok = db_ok and redis_ok
    response.status_code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ok" if all_ok else "unavailable",
        "checks": {
            "postgres": "ok" if db_ok else "unavailable",
            "redis": "ok" if redis_ok else "unavailable",
        },
    }
