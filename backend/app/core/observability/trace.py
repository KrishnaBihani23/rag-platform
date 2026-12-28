"""An in-memory record of what one request did, before anything is exported.

The pipeline talks to this, never to Langfuse. Three reasons, in order of how
much they matter:

1. A chat must not be able to fail because a tracing backend is unreachable. If
   the pipeline called an SDK directly, every observation would be a place where
   a network client, a queue or an auth error could surface into a user's answer.
   Recording to a list cannot fail.

2. The sampling rule ("a fraction of chats, plus every failure") can only be
   evaluated once the request has finished, because whether it failed is not
   known until then. Recording first and deciding afterwards is the only way to
   honour it; an SDK that samples at trace-start cannot.

3. Testing. Asserting the shape of a trace tree means asserting on a list of
   dataclasses, with no mock SDK and no network.

The cost is one list of small dataclasses per request, which is noise next to a
1.1 s cross-encoder pass.

CONTENT vs METADATA is the load-bearing distinction in this module. `input` and
`output` hold user-visible text and are only exported when content capture is
on, and only after masking. `metadata` holds ids, scores, counts and timings and
is always exported - so nothing that could identify a person may be put there.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

# Langfuse's levels. ERROR is what turns a span red in their UI and what their
# alerting keys on, so a failure recorded without it is a failure nobody sees.
LEVEL_DEFAULT = "DEFAULT"
LEVEL_WARNING = "WARNING"
LEVEL_ERROR = "ERROR"


@dataclass
class Observation:
    """One step. `kind` is "span" for work and "generation" for a model call."""

    name: str
    kind: str = "span"
    start_ns: int = 0
    end_ns: int | None = None
    # CONTENT: exported only when capture is on, always masked first.
    input: Any = None
    output: Any = None
    # NON-CONTENT: always exported. Ids, scores, counts, timings - never text.
    metadata: dict[str, Any] = field(default_factory=dict)
    level: str = LEVEL_DEFAULT
    status_message: str | None = None
    # Generations only.
    model: str | None = None
    usage: dict[str, int] | None = None
    cost_inr: float | None = None

    @property
    def duration_ms(self) -> int | None:
        if self.end_ns is None:
            return None
        return int((self.end_ns - self.start_ns) / 1_000_000)

    def set(
        self,
        *,
        input: Any = None,  # noqa: A002 - matches the Langfuse field name
        output: Any = None,
        model: str | None = None,
        usage: dict[str, int] | None = None,
        cost_inr: float | None = None,
        **metadata: Any,
    ) -> None:
        """Adds to the observation. Keyword extras land in metadata."""
        if input is not None:
            self.input = input
        if output is not None:
            self.output = output
        if model is not None:
            self.model = model
        if usage is not None:
            self.usage = usage
        if cost_inr is not None:
            self.cost_inr = cost_inr
        self.metadata.update(metadata)

    def fail(self, code: str, message: str | None = None) -> None:
        """Marks this step as the one that broke.

        Recorded on the observation where it happened rather than on the trace,
        so that "the embedding provider timed out" and "the chat model refused"
        are distinguishable at a glance instead of both being a red request.
        """
        self.level = LEVEL_ERROR
        self.status_message = message or code
        self.metadata["error_code"] = code


@dataclass
class RequestTrace:
    """One traced request: a name, some trace-level attributes, and the steps.

    The observation list is flat. The pipeline is a sequence of stages, not a
    tree, and flattening keeps the exported trace readable - a nested span per
    stage would add depth that carries no information.
    """

    name: str
    session_id: str | None = None
    user_id: str | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # CONTENT: the question and the final answer.
    input: Any = None
    output: Any = None
    observations: list[Observation] = field(default_factory=list)
    start_ns: int = field(default_factory=time.monotonic_ns)
    end_ns: int | None = None
    # Minted by us, not by the backend, so that it can be written onto the
    # message row during persist - which happens before the trace is sent. 32 hex
    # characters is a valid W3C trace id, which is what Langfuse wants.
    trace_id: str | None = None
    # What roll() said at the start; should_trace() has the final say.
    sampled_in: bool = True
    # Cached result of should_trace(), so that "is this trace being kept?" gives
    # the same answer to the row writer and to the exporter.
    decision: bool | None = None

    @property
    def had_error(self) -> bool:
        return any(o.level == LEVEL_ERROR for o in self.observations)

    @property
    def duration_ms(self) -> int | None:
        if self.end_ns is None:
            return None
        return int((self.end_ns - self.start_ns) / 1_000_000)

    def observation(self, name: str) -> Observation | None:
        """The first observation with this name, for tests and for lookups."""
        return next((o for o in self.observations if o.name == name), None)

    @contextmanager
    def observe(self, name: str, *, kind: str = "span", **metadata: Any) -> Iterator[Observation]:
        """Records one step, timing it and catching nothing.

        Exceptions are marked on the observation and then re-raised: tracing
        must never change control flow, so a step that fails still fails.
        """
        record = Observation(name=name, kind=kind, start_ns=time.monotonic_ns())
        record.metadata.update(metadata)
        self.observations.append(record)
        try:
            yield record
        except BaseException as exc:  # noqa: BLE001 - re-raised immediately below
            if record.level != LEVEL_ERROR:
                record.fail(type(exc).__name__, str(exc)[:200])
            raise
        finally:
            record.end_ns = time.monotonic_ns()

    def start(self, name: str, *, kind: str = "span", **metadata: Any) -> Observation:
        """Begins an observation the caller will end itself.

        For work that cannot sit inside a `with` block - chiefly the streaming
        model call, which yields to its consumer mid-flight and may be abandoned
        there. Wrapping that in a context manager would record a client
        disconnect as a GeneratorExit failure of our own.
        """
        record = Observation(name=name, kind=kind, start_ns=time.monotonic_ns())
        record.metadata.update(metadata)
        self.observations.append(record)
        return record

    def stop(self, record: Observation) -> None:
        """Ends an observation started with start(). Idempotent."""
        if record.end_ns is None:
            record.end_ns = time.monotonic_ns()

    def record_stage(self, name: str, duration_ms: int, **metadata: Any) -> Observation:
        """Appends a stage whose duration was measured somewhere else.

        The ingestion pipeline times its own stages internally and runs two of
        them inside a single worker thread, so wrapping them from outside would
        either merge them or report the wrong durations. Taking the measured
        number is more honest than re-deriving a worse one.
        """
        end = time.monotonic_ns()
        record = Observation(
            name=name,
            start_ns=end - duration_ms * 1_000_000,
            end_ns=end,
        )
        record.metadata.update(metadata)
        self.observations.append(record)
        return record

    def generation(self, name: str, **metadata: Any) -> Any:
        """A model call. Billed differently by Langfuse and shown differently."""
        return self.observe(name, kind="generation", **metadata)

    def finish(self) -> None:
        self.end_ns = time.monotonic_ns()
