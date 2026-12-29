"""The only module that knows Langfuse exists.

It receives finished RequestTraces and replays them into the SDK. Replaying
rather than instrumenting live is what lets the sampling rule see the outcome
before deciding (see trace.py), and it is why an unreachable Langfuse cannot
slow a chat down: by the time anything is sent, the answer has already been
streamed to the user.

NEVER RAISES. Every public method swallows its exceptions and logs them. A
tracing backend is not a dependency of answering a question, and the moment it
behaves like one it becomes the least reliable part of the product.

litellm's own Langfuse callback is deliberately NOT enabled anywhere. It would
emit a second trace per request - a flat one, with none of the retrieval stages -
doubling the billable units to say less.
"""

from __future__ import annotations

import inspect
from functools import cache
from typing import Any

import structlog

from app.core.config import Settings
from app.core.observability.exporter import PreparedTrace, prepare
from app.core.observability.trace import LEVEL_ERROR, RequestTrace

logger = structlog.get_logger(__name__)

# How long shutdown will wait for buffered traces to be sent. Short on purpose:
# losing the last few traces costs nothing, and holding a deploy open costs real
# time on every release.
FLUSH_TIMEOUT_S = 3.0


@cache
def _supports_explicit_timing() -> bool:
    """Whether the installed SDK lets an observation be backdated.

    Traces are replayed after the fact, so without this every observation would
    be stamped with the replay time and appear to take no time at all. When the
    SDK does not support it, the real durations are still reported in metadata -
    see _observation_metadata - so the information survives either way.
    """
    try:
        from langfuse import Langfuse

        signature = inspect.signature(Langfuse.start_observation)
        return "start_time" in signature.parameters
    except Exception:  # noqa: BLE001 - a missing SDK is not an error here
        return False


class LangfuseExporter:
    """Replays finished traces into Langfuse."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None
        self._broken = False

    # --- client ----------------------------------------------------------
    def _get_client(self) -> Any:
        """Built on first export, not in __init__.

        Importing the SDK pulls in OpenTelemetry, which is not free, and a
        process that never traces anything should not pay for it.
        """
        if self._client is not None or self._broken:
            return self._client
        try:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=self._settings.langfuse_public_key,
                secret_key=self._settings.langfuse_secret_key,
                base_url=self._settings.langfuse_host,
                # Our own sampling decided this trace was worth sending, so the
                # SDK must not then drop it. See sampling.should_trace.
                sample_rate=1.0,
                # Masking already happened in exporter.prepare, on our side of
                # the boundary. Doing it here as well would mean trusting a
                # vendor's export hook with unmasked text, which is the thing
                # being avoided.
            )
        except Exception:  # noqa: BLE001
            # One failure to construct means every later attempt would fail the
            # same way; retrying per request would add latency to every chat.
            self._broken = True
            logger.warning("langfuse_client_unavailable", exc_info=True)
        return self._client

    # --- export ------------------------------------------------------------
    def export(self, trace: RequestTrace) -> str | None:
        try:
            return self._export(trace)
        except Exception:  # noqa: BLE001 - telemetry must never surface
            logger.warning("langfuse_export_failed", trace_name=trace.name, exc_info=True)
            return None

    def _export(self, trace: RequestTrace) -> str | None:
        client = self._get_client()
        if client is None:
            return None

        payload = prepare(trace, self._settings)
        timing = _supports_explicit_timing()

        root_kwargs: dict[str, Any] = {
            "as_type": "span",
            "name": payload.name,
            "input": payload.input,
            "output": payload.output,
            "metadata": payload.metadata,
        }
        if timing:
            root_kwargs["start_time"] = _as_datetime(trace.start_ns)

        # The id is LANGFUSE'S to choose. An earlier version minted one here and
        # wrote it onto the message row before exporting, on the assumption that
        # trace_context would pin it; it does not, the SDK assigned its own, and
        # every stored link pointed at a trace that did not exist. The id is now
        # read back after export and the row updated - see
        # app.modules.generation.pipeline._attach_trace_id.
        with client.start_as_current_observation(**root_kwargs) as root:
            with self._trace_attributes(payload):
                for entry in payload.observations:
                    self._emit_observation(root, entry, timing=timing)
            trace.trace_id = client.get_current_trace_id()

        return trace.trace_id

    def flush(self) -> None:
        """Drains the SDK's queue, with a hard deadline.

        Called from the API's shutdown and the Celery worker's. Without a flush a
        worker exits with its buffer unsent and the traces for the last job of
        every deploy are simply missing.

        The DEADLINE is not optional, and was added because the test for an
        unreachable host caught this: the SDK's flush delegates to the
        OpenTelemetry batch processor, which retries with backoff, so against a
        dead Langfuse it blocks for tens of seconds. That is a telemetry backend
        adding half a minute to every deploy's shutdown - exactly the kind of
        coupling this whole module exists to prevent. The thread is a daemon, so
        if it never returns it dies with the process and a few traces are lost,
        which is the correct thing to lose.
        """
        if self._client is None:
            return

        import threading

        def _drain() -> None:
            try:
                self._client.flush()
            except Exception:  # noqa: BLE001 - shutdown must not fail on telemetry
                logger.warning("langfuse_flush_failed", exc_info=True)

        worker = threading.Thread(target=_drain, name="langfuse-flush", daemon=True)
        worker.start()
        worker.join(timeout=FLUSH_TIMEOUT_S)
        if worker.is_alive():
            logger.warning("langfuse_flush_timed_out", seconds=FLUSH_TIMEOUT_S)

    def _trace_attributes(self, payload: PreparedTrace) -> Any:
        """A context manager that stamps session, user and tags on the trace.

        `propagate_attributes` is the only API the v5 SDK has for this. There is
        no update_trace or update_current_trace - an earlier version of this
        module looked for both, found neither, and silently shipped every trace
        without a session id or tags. The tags are how a trace is found by tenant,
        so losing them quietly made the traces much less useful than they looked.
        """
        from contextlib import nullcontext

        from langfuse import propagate_attributes

        attributes: dict[str, Any] = {}
        if payload.session_id:
            attributes["session_id"] = payload.session_id
        if payload.user_id:
            attributes["user_id"] = payload.user_id
        if payload.tags:
            attributes["tags"] = payload.tags
        if payload.metadata:
            # None-valued keys are dropped: the SDK logs a warning for each one
            # it is handed, and a config snapshot legitimately carries Nones for
            # the stages an answer skipped (no gate on a greeting, no model on a
            # refusal). 354 warnings in one evaluation run is how that was found.
            attributes["metadata"] = {
                key: value for key, value in payload.metadata.items() if value is not None
            }
        if not attributes:
            return nullcontext()
        return propagate_attributes(**attributes)

    def _emit_observation(self, root: Any, entry: dict[str, Any], *, timing: bool) -> None:
        kwargs: dict[str, Any] = {
            "name": entry["name"],
            "as_type": entry["kind"],
            "input": entry["input"],
            "output": entry["output"],
            "metadata": _observation_metadata(entry),
        }
        if entry["kind"] == "generation":
            if entry.get("model"):
                kwargs["model"] = entry["model"]
            usage = entry.get("usage")
            if usage:
                kwargs["usage_details"] = usage
        if entry["level"] == LEVEL_ERROR:
            # Accepted on creation by this SDK, which is simpler and more
            # reliable than updating afterwards.
            kwargs["level"] = LEVEL_ERROR
            kwargs["status_message"] = entry.get("status_message") or "error"
        if timing:
            kwargs["start_time"] = _as_datetime(entry["start_ns"])

        child = root.start_observation(**kwargs)
        end_kwargs: dict[str, Any] = {}
        if timing and entry.get("end_ns"):
            end_kwargs["end_time"] = _as_datetime(entry["end_ns"])
        try:
            child.end(**end_kwargs)
        except TypeError:
            child.end()


def _observation_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    """Metadata plus the measured duration.

    duration_ms is included unconditionally, not only when backdating is
    unsupported: it is the authoritative number either way, since the span
    timestamps are a replay of work that happened earlier.
    """
    metadata = dict(entry["metadata"])
    if entry.get("duration_ms") is not None:
        metadata["duration_ms"] = entry["duration_ms"]
    if entry.get("cost_inr") is not None:
        metadata["cost_inr"] = entry["cost_inr"]
    return metadata


def _as_datetime(monotonic_ns: int) -> Any:
    """Converts a monotonic reading to a wall-clock datetime.

    time.monotonic_ns has no defined epoch - it is only meaningful as a
    difference - so the offset between the two clocks is measured once and
    applied. Taken per call rather than cached because the process may have been
    running for a long time and a stale offset would drift.
    """
    import time
    from datetime import UTC, datetime

    offset_ns = time.time_ns() - time.monotonic_ns()
    return datetime.fromtimestamp((monotonic_ns + offset_ns) / 1_000_000_000, tz=UTC)
