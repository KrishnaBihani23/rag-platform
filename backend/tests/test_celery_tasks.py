from __future__ import annotations

from app.workers.celery_app import celery_app
from app.workers.tasks.system import ping


def test_ping_task_returns_pong() -> None:
    celery_app.conf.task_always_eager = True
    result = ping.delay()
    assert result.get(timeout=5) == "pong"
