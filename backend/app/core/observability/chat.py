"""Building the trace for one chat request.

Everything here is about what is safe to put on a trace that a third party
stores.

The user id is HASHED. Langfuse's user_id is useful - it is how "show me
everything this person asked" works - but the raw value is a dashboard user id or
a widget visitor id, and the first is a database key while the second follows
somebody around a website. A salted SHA-256 keeps the grouping and loses the
identity, and the salt means a leaked trace export cannot be matched back
against our own ids by hashing them.

An email address is never used, hashed or otherwise.
"""

from __future__ import annotations

import hashlib
from uuid import UUID

import structlog

from app.core.config import Settings, get_settings
from app.core.observability.exporter import get_exporter
from app.core.observability.sampling import TraceOutcome, roll, should_trace
from app.core.observability.trace import RequestTrace

logger = structlog.get_logger(__name__)

# Distinguishes our hashes from a bare SHA-256 of the same id, so that a value
# taken from a trace cannot be confirmed against an id taken from elsewhere.
_HASH_NAMESPACE = "rag-platform/trace-subject/v1"


def subject_hash(value: str | UUID | None) -> str | None:
    """A stable pseudonym for one person. Not reversible, not cross-referenceable."""
    if value is None:
        return None
    digest = hashlib.sha256(f"{_HASH_NAMESPACE}:{value}".encode()).hexdigest()
    # Half the digest is 128 bits: still collision-free at any plausible scale,
    # and short enough to read in a UI.
    return digest[:32]


def build_chat_trace(
    *,
    tenant_id: UUID,
    bot_id: UUID,
    channel: str,
    conversation_id: UUID | None,
    user_id: UUID | None,
    visitor_id: str | None,
    config: dict[str, object],
    settings: Settings | None = None,
) -> RequestTrace:
    """One trace per chat request.

    session_id is the conversation, which is what makes a multi-turn exchange
    read as one thread in the UI rather than as unrelated requests.
    """
    cfg = settings or get_settings()
    return RequestTrace(
        name="chat",
        session_id=str(conversation_id) if conversation_id else None,
        # The dashboard user when there is one, the visitor otherwise. Both
        # hashed; neither is ever sent raw.
        user_id=subject_hash(user_id or visitor_id),
        tags=[
            f"tenant:{tenant_id}",
            f"bot:{bot_id}",
            f"channel:{channel}",
            f"env:{cfg.env}",
        ],
        metadata=dict(config),
        sampled_in=roll(cfg),
        # No id yet. Langfuse assigns it at export time and it is read back then
        # - see finalise() and pipeline._attach_trace_id. Minting one here and
        # storing it before export looked tidier and was wrong: trace_context
        # does not pin the id, so every stored link pointed at nothing.
    )


def build_job_trace(
    *,
    kind: str,
    tenant_id: UUID,
    job_id: UUID,
    source_id: UUID | None = None,
    document_id: UUID | None = None,
    settings: Settings | None = None,
) -> RequestTrace:
    """One trace per ingestion job - never one per page.

    A crawl of 200 pages is one unit of work a human cares about. Tracing each
    page separately would multiply the billable units by two hundred and bury the
    thing anyone actually looks at ("did this crawl work, and where did the time
    go?") under a list of near-identical fetches. Per-page detail belongs in
    crawl_pages, which is queryable and costs nothing.

    Ingestion is always traced when tracing is on: jobs are rare compared with
    chats, and a sampled-out failed import is an unanswerable support ticket.
    """
    cfg = settings or get_settings()
    tags = [f"tenant:{tenant_id}", f"job:{kind}", f"env:{cfg.env}"]
    if source_id:
        tags.append(f"source:{source_id}")
    return RequestTrace(
        name=f"ingest.{kind}",
        session_id=str(job_id),
        user_id=None,
        tags=tags,
        metadata={
            "job_id": str(job_id),
            "tenant_id": str(tenant_id),
            "source_id": str(source_id) if source_id else None,
            "document_id": str(document_id) if document_id else None,
        },
        sampled_in=True,
        # The id is Langfuse's to assign at export time, as for chat traces.
    )


def trace_url(trace_id: str, settings: Settings | None = None) -> str | None:
    """A link into Langfuse, for the debug panel.

    Returns None unless SHOW_TRACE_LINKS is on: customers have no Langfuse
    account, so for them the link is a dead end that also advertises which
    vendor holds their conversations.
    """
    cfg = settings or get_settings()
    if not cfg.show_trace_links or not trace_id:
        return None
    return f"{cfg.langfuse_host.rstrip('/')}/trace/{trace_id}"


def decide_export(trace: RequestTrace, *, feedback: str | None = None) -> bool:
    """Whether this trace is being kept. Computed once, then remembered.

    Both the row writer and the exporter ask, and they must not disagree: a
    message row holding a trace id for a trace that was never sent is a link to
    nowhere, and the dashboard would offer it.
    """
    if trace.decision is None:
        trace.decision = should_trace(
            sampled_in=trace.sampled_in,
            outcome=TraceOutcome(had_error=trace.had_error, feedback=feedback),
        )
    return trace.decision


def will_be_traced(trace: RequestTrace) -> bool:
    """Whether this trace is being kept, for callers that need to know early."""
    return decide_export(trace)


# How long the send may take before it is abandoned. The answer has already
# reached the user by then, so the only thing at stake is how long the stream
# stays open before its `done` frame - but against an unreachable host the SDK's
# first attempt blocks for about six seconds, and six seconds of dead air at the
# end of every answer is not a reasonable price for telemetry.
EXPORT_TIMEOUT_S = 3.0


def finalise(trace: RequestTrace) -> None:
    """Ends the trace and sends it if it is being kept, within a deadline.

    Called after the answer has already reached the user. Never raises: the
    exporter swallows its own failures, and this swallows anything it misses.
    """
    trace.finish()
    if not decide_export(trace):
        return

    import threading

    def _send() -> None:
        try:
            get_exporter().export(trace)
        except Exception:  # noqa: BLE001 - telemetry must never surface into a chat
            logger.warning("trace_export_failed", trace_name=trace.name, exc_info=True)

    worker = threading.Thread(target=_send, name="trace-export", daemon=True)
    worker.start()
    # Waited on, not fired and forgotten, because the backend assigns the trace
    # id and the caller writes it onto the message row. A daemon thread that
    # overruns is abandoned: the trace may still arrive, the id is simply not
    # recorded, and that is the right thing to lose.
    worker.join(timeout=EXPORT_TIMEOUT_S)
    if worker.is_alive():
        logger.warning("trace_export_timed_out", seconds=EXPORT_TIMEOUT_S)
