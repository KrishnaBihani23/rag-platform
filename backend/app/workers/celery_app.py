"""Celery application. Broker and result backend both read from REDIS_URL."""

from __future__ import annotations

from celery import Celery

from app.core.config import get_settings

_settings = get_settings()

celery_app = Celery(
    "rag_platform",
    broker=_settings.redis_url,
    backend=_settings.redis_url,
    include=[
        "app.workers.tasks.system",
        "app.workers.tasks.auth",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)
