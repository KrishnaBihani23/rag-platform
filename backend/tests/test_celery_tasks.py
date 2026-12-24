from __future__ import annotations

from collections.abc import Iterator

import pytest

from app.workers.celery_app import celery_app
from app.workers.tasks.system import ping


@pytest.fixture
def eager_mode() -> Iterator[None]:
    """Runs tasks inline, and puts the flag back afterwards.

    Restoring matters: task_always_eager is global process state, and leaving it
    on silently turned test_celery_worker_integration into another eager test
    instead of the real-broker test it is meant to be.
    """
    previous = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    try:
        yield
    finally:
        celery_app.conf.task_always_eager = previous


def test_ping_task_returns_pong(eager_mode: None) -> None:
    result = ping.delay()
    assert result.get(timeout=5) == "pong"
