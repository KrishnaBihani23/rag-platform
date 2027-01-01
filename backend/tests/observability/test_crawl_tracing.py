"""One trace per crawl job, with a span per stage and one per BATCH.

Earlier reports contradicted each other about whether crawl jobs were traced at
all, which is its own finding: nothing asserted it. They are, and the shape
matters in a way that is easy to get wrong in the expensive direction.

A 200-page crawl is ONE unit of work a human cares about. A span per page would
multiply the billable observations by two hundred and bury the question anybody
actually asks, which is "how long did this crawl take and where did the time
go?". A span per batch answers that at a twentieth of the cost, and the per-page
detail lives in crawl_pages, which is queryable and free.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from app.core.config import get_settings
from app.core.observability.exporter import MemoryExporter, set_exporter

pytestmark = pytest.mark.asyncio


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "1.0")
    get_settings.cache_clear()

    memory = MemoryExporter()
    set_exporter(memory)
    try:
        yield memory
    finally:
        set_exporter(None)
        get_settings.cache_clear()


async def test_a_crawl_produces_one_trace_with_a_span_per_stage_and_per_batch(
    exporter: MemoryExporter,
) -> None:
    from app.core.observability.chat import build_job_trace, finalise

    trace = build_job_trace(kind="crawl", tenant_id=uuid4(), job_id=uuid4(), source_id=uuid4())
    with trace.observe("crawl") as step:
        step.set(pages_seen=37, fetched=30)
    for number in (1, 2, 3):
        with trace.observe(f"build.batch.{number}") as step:
            step.set(pages=10, documents_indexed=number * 10)
    with trace.observe("finalise") as step:
        step.set(chunks=94)
    finalise(trace)

    assert len(exporter.traces) == 1, "one trace per crawl job, not one per page"
    exported = exporter.last
    names = [observation["name"] for observation in exported.observations]

    assert names[0] == "crawl"
    assert names[-1] == "finalise"
    batches = [name for name in names if name.startswith("build.batch.")]
    assert batches == ["build.batch.1", "build.batch.2", "build.batch.3"]
    assert all(observation["duration_ms"] is not None for observation in exported.observations)


async def test_the_trace_is_never_one_observation_per_page(
    exporter: MemoryExporter,
) -> None:
    """A guard against the obvious regression: instrumenting the page loop."""
    import inspect

    from app.workers.tasks import crawl as crawl_task

    source = inspect.getsource(crawl_task._run_crawl)
    # The only observations a crawl opens.
    opened = [line for line in source.splitlines() if "trace.observe(" in line]
    assert len(opened) == 3, opened
    assert any('"crawl"' in line for line in opened)
    assert any("build.batch." in line for line in opened)
    assert any('"finalise"' in line for line in opened)

    # And the per-page callback does not open one.
    on_page = source[source.index("async def on_page(") : source.index("async def on_batch(")]
    assert "trace.observe" not in on_page


async def test_the_batch_span_carries_what_the_batch_cost(
    exporter: MemoryExporter,
) -> None:
    from app.core.observability.chat import build_job_trace, finalise

    trace = build_job_trace(kind="crawl", tenant_id=uuid4(), job_id=uuid4(), source_id=uuid4())
    with trace.observe("build.batch.1") as step:
        step.set(pages=10, documents_indexed=8, chunks=21)
    finalise(trace)

    observation = exporter.last.observations[0]
    metadata = observation.get("metadata") or {}
    assert metadata.get("pages") == 10
    assert metadata.get("documents_indexed") == 8
    assert metadata.get("chunks") == 21
