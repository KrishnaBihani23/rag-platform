"""System-level tasks: used to verify the worker is alive and wired up correctly."""

from __future__ import annotations

from app.workers.celery_app import celery_app


@celery_app.task(name="system.ping")  # type: ignore[misc]
def ping() -> str:
    """Trivial liveness task for the Celery worker."""
    return "pong"
