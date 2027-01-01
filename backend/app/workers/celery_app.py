"""Celery application. Broker and result backend both read from REDIS_URL."""

from __future__ import annotations

from celery import Celery

# Registers every ORM model, so a task that touches `chunks` can resolve its
# foreign key to `tenants` even though no task imports the tenants module. See
# app/models.py - this is the import that stops it being "unused".
from app import models as _models  # noqa: F401
from app.core.config import assert_crawler_config, assert_reranker_config, get_settings

# Registers the worker_process_init hook that preloads tiktoken and warms the
# embedding connection in each forked child. See app/workers/startup.py.
from app.workers import startup as _startup  # noqa: F401

_settings = get_settings()
# The worker is the process that actually fetches URLs, so this matters here
# even more than in the API.
assert_crawler_config(_settings)
# The workers preload the reranker per forked child, so they need the same check.
assert_reranker_config(_settings)

celery_app = Celery(
    "rag_platform",
    broker=_settings.redis_url,
    backend=_settings.redis_url,
    include=[
        "app.workers.tasks.system",
        "app.workers.tasks.auth",
        "app.workers.tasks.ingestion",
        "app.workers.tasks.crawl",
        "app.workers.tasks.evaluation",
        "app.workers.tasks.calibration",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_default_queue="default",
    # Crawls get their own queue, served by its own worker. A crawl runs for
    # minutes; on the shared queue it would sit in front of every other tenant's
    # file upload. The routing lives here rather than on each task so that the
    # queue layout is visible in one place.
    task_routes={
        "crawl.*": {"queue": "crawl"},
        # Evaluation runs are long and provider-bound; one tuning run must not
        # sit in front of every tenant's file upload. Served by the default
        # worker rather than its own service, because evals are started
        # deliberately by one person, not continuously by customers.
        "eval.*": {"queue": "eval"},
    },
)
