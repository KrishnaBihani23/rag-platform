"""Where a finished RequestTrace goes.

An indirection with exactly two jobs.

The first is the capture rule, applied here and nowhere else: `input` and
`output` are user content and are dropped entirely unless capture is enabled,
and masked when it is; `metadata` is ids, scores, counts and timings and always
goes. Putting that in one function is what makes "we never send a visitor's
phone number to a third party" a property of the system rather than a habit.

The second is that tests need to assert the shape of a trace without a network.
MemoryExporter is not a mock of Langfuse - it is the same interface, recording to
a list, so the tests assert on the structure that the real exporter is handed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import structlog

from app.core.config import Settings, get_settings
from app.core.observability.masking import mask
from app.core.observability.trace import RequestTrace

logger = structlog.get_logger(__name__)


class TraceExporter(Protocol):
    """Sends one finished trace. Must never raise and must never block."""

    def export(self, trace: RequestTrace) -> str | None:
        """Returns the backend's trace id, when it assigns one."""
        ...

    def flush(self) -> None:
        """Blocks until queued traces have been sent. For shutdown only."""
        ...


@dataclass
class PreparedTrace:
    """A trace with the capture rule already applied. What exporters send."""

    name: str
    session_id: str | None
    user_id: str | None
    tags: list[str]
    metadata: dict[str, Any]
    input: Any
    output: Any
    observations: list[dict[str, Any]] = field(default_factory=list)


def prepare(trace: RequestTrace, settings: Settings | None = None) -> PreparedTrace:
    """Applies the content-capture rule and the mask.

    Masking runs even when the text came from our own prompt rather than from a
    user: a retrieved chunk is content a customer uploaded, and a "Contact us"
    page scraped by the crawler is full of exactly the phone numbers and email
    addresses this is here to keep out.
    """
    cfg = settings or get_settings()
    capture = cfg.langfuse_capture_content

    def content(value: Any) -> Any:
        return mask(value) if capture else None

    observations = []
    for record in trace.observations:
        entry: dict[str, Any] = {
            "name": record.name,
            "kind": record.kind,
            "start_ns": record.start_ns,
            "end_ns": record.end_ns,
            "duration_ms": record.duration_ms,
            "level": record.level,
            "status_message": record.status_message,
            # Never gated: by construction this holds no text. Still masked, so
            # that a future field added here cannot become a leak.
            "metadata": mask(dict(record.metadata)),
            "input": content(record.input),
            "output": content(record.output),
        }
        if record.kind == "generation":
            entry["model"] = record.model
            entry["usage"] = record.usage
            entry["cost_inr"] = record.cost_inr
        observations.append(entry)

    return PreparedTrace(
        name=trace.name,
        session_id=trace.session_id,
        user_id=trace.user_id,
        tags=list(trace.tags),
        metadata=mask(dict(trace.metadata)),
        input=content(trace.input),
        output=content(trace.output),
        observations=observations,
    )


class MemoryExporter:
    """Keeps traces in a list. Used by the test suite and by nothing else."""

    def __init__(self) -> None:
        self.traces: list[PreparedTrace] = []
        self.raw: list[RequestTrace] = []
        self.flushes = 0

    def export(self, trace: RequestTrace) -> str | None:
        self.raw.append(trace)
        self.traces.append(prepare(trace))
        # Assigned here, exactly as the real exporter does: the backend decides
        # the id, and the caller reads it back off the trace afterwards.
        trace.trace_id = f"memory-{len(self.traces)}"
        return trace.trace_id

    def flush(self) -> None:
        self.flushes += 1

    def clear(self) -> None:
        self.traces.clear()
        self.raw.clear()
        self.flushes = 0

    # --- assertions the tests reach for -----------------------------------
    @property
    def last(self) -> PreparedTrace:
        assert self.traces, "no trace was exported"
        return self.traces[-1]

    def observation_names(self, index: int = -1) -> list[str]:
        return [o["name"] for o in self.traces[index].observations]


class NullExporter:
    """Drops everything. The default when tracing is off."""

    def export(self, trace: RequestTrace) -> str | None:
        return None

    def flush(self) -> None:
        return None


_exporter: TraceExporter | None = None


def get_exporter() -> TraceExporter:
    """The process-wide exporter, built on first use.

    Lazy because importing the Langfuse SDK costs real time and a worker that
    never traces should not pay it, and because the settings it reads are not
    final at import time under pytest.
    """
    global _exporter
    if _exporter is None:
        settings = get_settings()
        if not settings.langfuse_active:
            _exporter = NullExporter()
        else:
            from app.core.observability.langfuse_exporter import LangfuseExporter

            _exporter = LangfuseExporter(settings)
    return _exporter


def set_exporter(exporter: TraceExporter | None) -> None:
    """Installs an exporter. Tests use this; production never calls it."""
    global _exporter
    _exporter = exporter


def flush_traces() -> None:
    """Called from the API's shutdown and the Celery worker's.

    Without it a short-lived worker exits with its buffer unsent, and the traces
    for the last job of every deploy are simply missing.
    """
    if _exporter is None:
        return
    try:
        _exporter.flush()
    except Exception:  # noqa: BLE001 - shutdown must not fail on telemetry
        logger.warning("trace_flush_failed", exc_info=True)
