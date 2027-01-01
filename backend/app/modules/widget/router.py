"""The public widget API, mounted at /w/v1.

A deliberately different surface from the dashboard's:

* NO COOKIES. The widget runs on somebody else's domain, so a cookie would be
  third-party and blocked by default in every current browser. Authentication is
  a short-lived bearer token instead, which also means no CSRF surface - there is
  nothing ambient for a hostile page to ride on.
* CORS per endpoint, not per app. `/session` reflects the caller's origin only
  when that origin is allowed for that specific bot; `/chat` only ever allows
  WIDGET_ORIGIN, because it is called from our own iframe and from nowhere else.
* Every handler opens a tenant_session for the TOKEN'S tenant. Isolation is then
  a property of the schema rather than of each handler remembering to filter.

Ordering matters in the chat handler: every limit is checked before the model is
called. A quota enforced after the completion has been paid for protects nothing.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID, uuid4

import structlog
from fastapi import APIRouter, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, update

from app.core.config import get_settings
from app.core.db import async_session_factory
from app.core.errors import AppError
from app.core.tenancy import tenant_session
from app.modules.generation.models import Conversation, Message
from app.modules.widget import limits as widget_limits
from app.modules.widget import tokens
from app.modules.widget.models import Lead
from app.modules.widget.origins import is_origin_allowed
from app.modules.widget.service import (
    STATUS_DRAFT,
    ResolvedBot,
    UnknownBot,
    record_install_event,
    resolve,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/w/v1", tags=["widget"])

# Shorter than the playground's 1000: a widget message is a question from a
# stranger on a phone, and anything longer is a paste.
MAX_WIDGET_MESSAGE_CHARS = 500
MAX_COMMENT_CHARS = 500
# The config endpoint is the same for every visitor and changes when a customer
# edits their settings. Five minutes keeps a settings change feeling immediate
# while taking the per-visitor load off the database.
CONFIG_CACHE_SECONDS = 300
HISTORY_MESSAGES = 20


# --- payloads ----------------------------------------------------------------


class SessionRequest(BaseModel):
    site_key: str = Field(min_length=1, max_length=120)
    # Generated in the iframe and sent back so a returning visitor keeps their
    # conversation. Not a secret and not trusted for anything but grouping.
    visitor_id: str | None = Field(default=None, max_length=64)


class SessionResponse(BaseModel):
    token: str
    expires_at: datetime
    visitor_id: str
    bot_id: UUID


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: UUID | None = None


class FeedbackRequest(BaseModel):
    message_id: UUID
    rating: str = Field(pattern="^(up|down)$")
    comment: str | None = Field(default=None, max_length=MAX_COMMENT_CHARS)


class LeadRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    phone: str = Field(min_length=1, max_length=20)
    email: str | None = Field(default=None, max_length=200)
    course_interest: str | None = Field(default=None, max_length=120)
    conversation_id: UUID | None = None
    page_url: str | None = Field(default=None, max_length=500)
    consent: bool

    @field_validator("phone")
    @classmethod
    def _indian_mobile(cls, value: str) -> str:
        """Ten digits starting 6-9, with an optional +91.

        Validated because a lead with an unreachable number is not a lead, and
        the institute finds out only when they try to call. Normalised to bare
        digits so the dashboard shows one format.
        """
        digits = "".join(ch for ch in value if ch.isdigit())
        if digits.startswith("91") and len(digits) == 12:
            digits = digits[2:]
        elif digits.startswith("0") and len(digits) == 11:
            digits = digits[1:]
        if len(digits) != 10 or digits[0] not in "6789":
            raise ValueError("Enter a 10-digit mobile number starting with 6, 7, 8 or 9")
        return digits

    @field_validator("email")
    @classmethod
    def _looks_like_an_email(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        text = value.strip()
        local, _, domain = text.partition("@")
        if not local or not domain or "." not in domain or " " in text:
            raise ValueError("Enter a valid email address")
        return text.lower()

    @field_validator("consent")
    @classmethod
    def _consent_must_be_given(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Consent is required before we can store your details")
        return value


# --- helpers ------------------------------------------------------------------


def _client_ip(request: Request) -> str | None:
    """The caller's address.

    X-Forwarded-For's FIRST entry is the client when the chain is written by our
    own proxy. It is attacker-controllable in general, which is why it is only
    ever used for a hashed rate-limit key and never for an authorisation
    decision: the worst a forged value achieves is a fresh rate-limit bucket,
    and the per-visitor and per-bot limits still apply.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else None


def _not_found() -> HTTPException:
    """One 404 for every "no such bot" case.

    A disabled bot and a nonexistent one are the same answer on purpose: whether
    a given site key exists is not a public fact, and distinguishing them turns
    the endpoint into an oracle.
    """
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")


async def _authorise(authorization: str | None) -> tokens.WidgetToken:
    try:
        return tokens.decode(tokens.bearer(authorization))
    except tokens.InvalidToken as exc:
        logger.info("widget_token_rejected", reason=exc.reason)
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "token_invalid",
            "Your session has expired. Please reload the page.",
        ) from exc


def _limit_error(decision: widget_limits.LimitDecision) -> AppError:
    """One friendly message per limit. The widget shows these verbatim."""
    messages = {
        "visitor_minute": "You are sending messages very quickly. Please wait a moment.",
        "visitor_day": "You have asked a lot of questions today. Please try again tomorrow.",
        "ip_minute": "Too many messages from your network just now. Please wait a moment.",
        "bot_minute": "The assistant is very busy right now. Please try again in a minute.",
        "ip_sessions": "Too many attempts from your network. Please try again later.",
        "visitor_leads": "We already have your details. The institute will be in touch.",
    }
    return AppError(
        status.HTTP_429_TOO_MANY_REQUESTS,
        "rate_limited",
        messages.get(decision.scope or "", "Please slow down and try again shortly."),
        {"scope": decision.scope, "retry_after_seconds": decision.retry_after_seconds},
    )


def _unavailable() -> AppError:
    """503 when the rate-limit backend cannot be reached.

    A 503 rather than a 500: nothing is broken in the request, the dependency the
    spend guard needs is simply not answering, and a retry in a minute is the
    correct advice. The visitor is told that and nothing else - which service is
    down is not their problem and not their business.
    """
    return AppError(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "unavailable",
        widget_limits.UNAVAILABLE_MESSAGE,
    )


def _cors_for_origin(origin: str) -> dict[str, str]:
    """Reflects one allowed origin. Never a wildcard, never with credentials."""
    return {
        "Access-Control-Allow-Origin": origin,
        "Vary": "Origin",
        "Access-Control-Allow-Headers": "content-type",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Max-Age": "600",
    }


def _widget_cors() -> dict[str, str]:
    """For endpoints called only from our own iframe."""
    return {
        "Access-Control-Allow-Origin": get_settings().widget_origin,
        "Vary": "Origin",
        "Access-Control-Allow-Headers": "authorization, content-type",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    }


async def _resolve_or_404(site_key: str) -> ResolvedBot:
    try:
        return await resolve(site_key)
    except UnknownBot as exc:
        raise _not_found() from exc


# --- config --------------------------------------------------------------------


@router.get("/config/{site_key}")
async def widget_config(
    site_key: str,
    response: Response,
    origin: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    """The public fields the loader needs before any session exists.

    Unauthenticated by necessity: the loader has only a site key at this point.
    Everything returned comes from `public_fields()`, which is an explicit list
    rather than a serialiser exclusion - the cost of forgetting an exclusion here
    is publishing it to anyone holding a site key.

    A request from an origin the bot does NOT allow gets `{"enabled": false}` and
    nothing else. That does two jobs. It stops a stranger who copied the snippet
    from reading the institute's chatbot name, colours and welcome text. And it
    lets the loader stop right there: the alternative is a session request that
    returns 403, which the browser prints to the HOST page's console whatever the
    script does with it - a site owner whose domain is not on the allowlist should
    hear about it from their dashboard, not from errors in their own devtools.

    No Origin header means a same-origin request (our own frame) or a non-browser
    client; neither is a cross-site embed, and the data is public anyway.
    """
    bot = await _resolve_or_404(site_key)

    # Depends on the caller's Origin, so shared caches must key on it.
    response.headers["Vary"] = "Origin"
    response.headers["Cache-Control"] = f"public, max-age={CONFIG_CACHE_SECONDS}"
    # Readable from any page, because the loader runs on the customer's site.
    response.headers["Access-Control-Allow-Origin"] = "*"

    if origin is not None:
        settings = get_settings()
        first_party = {settings.widget_origin.rstrip("/"), settings.dashboard_origin.rstrip("/")}
        if origin.rstrip("/") not in first_party and is_origin_allowed(origin, bot.allowed) is None:
            return {"enabled": False}

    return {
        "enabled": True,
        **bot.config.public_fields(institute_name=bot.institute_name, status=bot.status),
    }


# --- session ---------------------------------------------------------------------


@router.options("/session")
async def session_preflight(
    request: Request, origin: Annotated[str | None, Header()] = None
) -> Response:
    """Answers the browser's preflight without revealing the allowlist.

    A preflight carries no body, so the site key is unknown here and the origin
    cannot be checked against a specific bot. It is answered permissively and the
    POST itself does the real check - which is safe because the preflight grants
    nothing: without a token the POST is the only thing that matters.
    """
    del request
    return Response(status_code=204, headers=_cors_for_origin(origin or "*"))


@router.post("/session")
async def create_session(
    payload: SessionRequest,
    request: Request,
    origin: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    """Issues a session token, if this page is allowed to embed this bot.

    This is the widget's entire security boundary. Everything downstream trusts
    the token, so the Origin check here is the thing that decides whether an
    arbitrary website can spend a tenant's quota.
    """
    bot = await _resolve_or_404(payload.site_key)

    matched = is_origin_allowed(origin, bot.allowed)
    if matched is None:
        logger.info(
            "widget_origin_refused",
            bot_id=str(bot.bot_id),
            # The attempted origin is logged; the response never echoes it back,
            # so the endpoint does not confirm what IS allowed.
            origin=(origin or "")[:200],
        )
        raise AppError(
            status.HTTP_403_FORBIDDEN,
            "origin_not_allowed",
            "This website is not allowed to use this chatbot.",
        )

    if bot.status == STATUS_DRAFT:
        raise AppError(
            status.HTTP_403_FORBIDDEN,
            "bot_not_live",
            "This chatbot is not published yet.",
        )

    ip_hash = widget_limits.hash_ip(_client_ip(request))
    try:
        decision = await widget_limits.check_session_creation(ip_hash)
    except widget_limits.LimitBackendUnavailable as exc:
        raise _unavailable() from exc
    if not decision.allowed:
        raise _limit_error(decision)

    visitor_id = (payload.visitor_id or "").strip() or uuid4().hex
    token, expires_at = tokens.issue(
        tenant_id=bot.tenant_id,
        bot_id=bot.bot_id,
        visitor_id=visitor_id,
        origin=origin or "",
    )
    await record_install_event(bot.tenant_id, bot.bot_id, matched.canonical)

    body = SessionResponse(
        token=token, expires_at=expires_at, visitor_id=visitor_id, bot_id=bot.bot_id
    )
    return JSONResponse(
        content=json.loads(body.model_dump_json()),
        # Reflected, not wildcarded: this response is only for the origin that
        # asked and was allowed.
        headers=_cors_for_origin(origin or ""),
    )


@router.post("/session/refresh")
async def refresh_session(
    authorization: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    """Extends a session while its token is still valid.

    Only while valid: an expired token cannot be refreshed, so a tab left open
    overnight starts a new session rather than extending an old one forever. The
    refresh count is carried so that cannot be circumvented by refreshing in a
    loop.
    """
    claims = await _authorise(authorization)
    if claims.refreshes >= tokens.MAX_REFRESHES:
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "token_invalid",
            "Your session has expired. Please reload the page.",
        )

    token, expires_at = tokens.issue(
        tenant_id=claims.tenant_id,
        bot_id=claims.bot_id,
        visitor_id=claims.visitor_id,
        origin=claims.origin,
        preview=claims.preview,
        refreshes=claims.refreshes + 1,
    )
    body = SessionResponse(
        token=token,
        expires_at=expires_at,
        visitor_id=claims.visitor_id,
        bot_id=claims.bot_id,
    )
    return JSONResponse(content=json.loads(body.model_dump_json()), headers=_widget_cors())


# --- conversation binding ----------------------------------------------------


async def _bound_conversation(
    session: Any, claims: tokens.WidgetToken, conversation_id: UUID | None
) -> UUID | None:
    """The conversation this token may continue; None means "start a new one".

    A conversation belongs to (bot_id, visitor_id). An id that is not THIS
    visitor's on THIS bot is a 404 - whether it belongs to another visitor,
    another bot, another tenant or nobody. Those cases are deliberately
    indistinguishable: answering differently would confirm that someone else's
    conversation exists, and conversation ids are not secrets a stranger should
    be able to probe.

    RLS has already hidden other tenants' rows; the bot and visitor filters are
    what separate visitors within one tenant.
    """
    if conversation_id is None:
        return None
    row: Conversation | None = await session.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.bot_id == claims.bot_id,
            Conversation.visitor_id == claims.visitor_id,
        )
    )
    if row is None:
        raise _not_found()
    return row.id


# --- chat ----------------------------------------------------------------------


@router.options("/chat")
async def chat_preflight() -> Response:
    return Response(status_code=204, headers=_widget_cors())


@router.post("/chat")
async def widget_chat(
    payload: ChatRequest,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    """Streams an answer to a visitor on a customer's website.

    Every limit is checked, and the monthly quota read, BEFORE answer_question is
    called. That ordering is the protection: afterwards the completion has
    already been bought.
    """
    claims = await _authorise(authorization)

    message = payload.message.strip()
    if not message:
        raise AppError(status.HTTP_400_BAD_REQUEST, "empty_message", "Please type a question.")
    if len(message) > MAX_WIDGET_MESSAGE_CHARS:
        raise AppError(
            status.HTTP_400_BAD_REQUEST,
            "message_too_long",
            f"Please keep your question under {MAX_WIDGET_MESSAGE_CHARS} characters.",
            {"max_chars": MAX_WIDGET_MESSAGE_CHARS},
        )

    ip_hash = widget_limits.hash_ip(_client_ip(request))
    try:
        decision = await widget_limits.check_message(
            visitor_id=claims.visitor_id, ip_hash=ip_hash, bot_id=claims.bot_id
        )
    except widget_limits.LimitBackendUnavailable as exc:
        # Fail CLOSED, before any model call. This endpoint is unauthenticated,
        # and these limits are the only thing between a public site key and a
        # paid completion per request.
        raise _unavailable() from exc
    if not decision.allowed:
        raise _limit_error(decision)

    from app.modules.generation.pipeline import BotContext
    from app.modules.ingestion.models import KnowledgeBase
    from app.modules.tenants.models import Bot, Tenant

    async with tenant_session(claims.tenant_id, session_factory=async_session_factory) as session:
        quota = await widget_limits.check_monthly_quota(session, claims.tenant_id)
        if not quota.allowed:
            # Deliberately not a 429: from the visitor's side nothing they did is
            # wrong, and the message says so without explaining the institute's
            # billing to them.
            raise AppError(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "quota_exceeded",
                "The assistant is unavailable right now. Please contact the " "institute directly.",
            )

        bot = await session.scalar(select(Bot).where(Bot.id == claims.bot_id))
        if bot is None:
            raise _not_found()
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == bot.kb_id)
        )
        tenant = await session.scalar(select(Tenant).where(Tenant.id == claims.tenant_id))
        conversation_id = await _bound_conversation(session, claims, payload.conversation_id)

        config = dict(bot.config or {})
        bot_context = BotContext(
            bot_id=bot.id,
            kb_id=bot.kb_id,
            name=config.get("display_name") or bot.name,  # type: ignore[arg-type]
            institute_name=tenant.name if tenant else bot.name,
            index_version=knowledge_base.active_index_version if knowledge_base else 1,
            config=config,
            pipeline_config=(dict(knowledge_base.pipeline_config or {}) if knowledge_base else {}),
        )

    from app.modules.generation.llm import get_llm
    from app.modules.generation.pipeline import answer_question
    from app.modules.ingestion.embedding import get_embedder
    from app.modules.retrieval.rerank import get_reranker

    embedder = get_embedder()
    reranker = get_reranker()
    llm = get_llm()
    # A preview conversation is stored as 'playground' so a customer trying their
    # own draft bot does not show up in their widget analytics as real traffic.
    channel = "playground" if claims.preview else "widget"

    def _sse(event: str, data: dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"

    async def stream() -> Any:
        try:
            async for event in answer_question(
                async_session_factory,
                tenant_id=claims.tenant_id,
                user_id=None,
                bot=bot_context,
                user_message=message,
                channel=channel,
                conversation_id=conversation_id,
                visitor_id=claims.visitor_id,
                embedder=embedder,
                reranker=reranker,
                llm=llm,
            ):
                yield _sse(event.type, event.data)
        except asyncio.CancelledError:
            logger.info("widget_client_disconnected", bot_id=str(claims.bot_id))
            raise
        except Exception:  # noqa: BLE001 - the stream must always terminate
            logger.exception("widget_stream_failed", bot_id=str(claims.bot_id))
            yield _sse(
                "error",
                {
                    "code": "internal_error",
                    "message": "Something went wrong. Please try again.",
                },
            )
            yield _sse("done", {})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            **_widget_cors(),
        },
    )


# --- history ---------------------------------------------------------------------


@router.get("/conversations/current")
async def current_conversation(
    conversation_id: UUID | None = None,
    authorization: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    """The last messages of the conversation this token is bound to.

    So reopening the panel shows what was already said rather than an empty box.
    A 404 for an id that is not this visitor's. The widget treats that as "start
    fresh" - a stored id whose conversation has been cleaned up is a normal thing
    - while a hostile caller learns nothing about whether the id exists.
    """
    claims = await _authorise(authorization)

    async with tenant_session(claims.tenant_id, session_factory=async_session_factory) as session:
        bound = await _bound_conversation(session, claims, conversation_id)
        messages: list[dict[str, Any]] = []
        if bound is not None:
            rows = (
                (
                    await session.execute(
                        select(Message)
                        .where(Message.conversation_id == bound)
                        .order_by(Message.created_at.desc())
                        .limit(HISTORY_MESSAGES)
                    )
                )
                .scalars()
                .all()
            )
            messages = [
                {
                    "id": str(row.id),
                    "role": row.role,
                    "content": row.content,
                    "answer_status": row.answer_status,
                    "feedback": row.feedback,
                    "created_at": row.created_at.isoformat(),
                }
                for row in reversed(rows)
            ]

    return JSONResponse(
        content={"conversation_id": str(bound) if bound else None, "messages": messages},
        headers=_widget_cors(),
    )


# --- feedback ---------------------------------------------------------------------


@router.options("/feedback")
async def feedback_preflight() -> Response:
    return Response(status_code=204, headers=_widget_cors())


@router.post("/feedback")
async def widget_feedback(
    payload: FeedbackRequest,
    authorization: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    """Thumbs up or down on one answer.

    Only on an assistant message in a conversation bound to this token - a
    visitor cannot rate somebody else's conversation, and the join through
    Conversation is what enforces it rather than a trusted id in the payload.
    """
    claims = await _authorise(authorization)

    async with tenant_session(claims.tenant_id, session_factory=async_session_factory) as session:
        row = (
            await session.execute(
                select(Message, Conversation)
                .join(Conversation, Conversation.id == Message.conversation_id)
                .where(
                    Message.id == payload.message_id,
                    Message.role == "assistant",
                    Conversation.bot_id == claims.bot_id,
                    Conversation.visitor_id == claims.visitor_id,
                )
            )
        ).first()
        if row is None:
            raise _not_found()
        message = row[0]

        await session.execute(
            update(Message)
            .where(Message.id == message.id)
            .values(
                feedback=payload.rating,
                feedback_comment=(payload.comment or "").strip() or None,
                feedback_at=datetime.now(UTC),
            )
        )
        trace_id = message.langfuse_trace_id

    logger.info(
        "widget_feedback",
        bot_id=str(claims.bot_id),
        message_id=str(payload.message_id),
        rating=payload.rating,
        # The comment text is NOT logged: it is a visitor's words about an answer
        # and belongs in the database, where tenant isolation applies to it.
        has_comment=bool(payload.comment),
    )

    if payload.rating == "down" and trace_id:
        _score_trace(trace_id, payload.comment)

    return JSONResponse(content={"status": "recorded"}, headers=_widget_cors())


def _score_trace(trace_id: str, comment: str | None) -> None:
    """Attaches a thumbs-down to the answer's Langfuse trace.

    A negative rating is the single most useful thing to be able to find later,
    and the sampling rule already keeps every such trace. Never raises: feedback
    must be recorded even when the tracing backend is down.
    """
    try:
        from app.core.observability.exporter import get_exporter

        exporter = get_exporter()
        client = getattr(exporter, "_get_client", None)
        if client is None:
            return
        instance = client()
        if instance is None:
            return
        instance.create_score(
            trace_id=trace_id,
            # One score per trace: the later comment updates the rating, not a duplicate.
            score_id=f"user-feedback-{trace_id}",
            name="user_feedback",
            value=0,
            data_type="NUMERIC",
            comment=(comment or "")[:500] or None,
        )
    except Exception:  # noqa: BLE001 - telemetry must never surface
        logger.warning("widget_feedback_score_failed", exc_info=True)


# --- leads -------------------------------------------------------------------------


@router.options("/leads")
async def leads_preflight() -> Response:
    return Response(status_code=204, headers=_widget_cors())


@router.post("/leads", status_code=status.HTTP_201_CREATED)
async def create_lead(
    payload: LeadRequest,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    """Stores an enquiry, with the exact consent text that was on screen."""
    claims = await _authorise(authorization)

    try:
        decision = await widget_limits.check_lead(claims.visitor_id)
    except widget_limits.LimitBackendUnavailable as exc:
        raise _unavailable() from exc
    if not decision.allowed:
        raise _limit_error(decision)

    from app.modules.tenants.models import Bot, Tenant
    from app.modules.widget.config import WidgetConfig

    ip_hash = widget_limits.hash_ip(_client_ip(request))
    async with tenant_session(claims.tenant_id, session_factory=async_session_factory) as session:
        bot = await session.scalar(select(Bot).where(Bot.id == claims.bot_id))
        if bot is None:
            raise _not_found()
        tenant = await session.scalar(select(Tenant).where(Tenant.id == claims.tenant_id))
        config = WidgetConfig.from_stored(dict(bot.config or {}))
        institute_name = tenant.name if tenant else bot.name

        conversation_id = await _bound_conversation(session, claims, payload.conversation_id)

        lead = Lead(
            tenant_id=claims.tenant_id,
            bot_id=claims.bot_id,
            conversation_id=conversation_id,
            name=payload.name.strip(),
            phone=payload.phone,
            email=payload.email,
            course_interest=(payload.course_interest or "").strip() or None,
            page_url=(payload.page_url or "").strip() or None,
            # Verbatim, because consent is a claim about what this person was
            # shown at this moment - not a pointer to a setting that can change.
            consent_text=config.lead_form.consent_text_for(institute_name),
            consent_at=datetime.now(UTC),
            ip_hash=ip_hash,
            user_agent=(request.headers.get("user-agent") or "")[:400] or None,
        )
        session.add(lead)
        await session.flush()
        lead_id = lead.id

    logger.info(
        "widget_lead_captured",
        bot_id=str(claims.bot_id),
        lead_id=str(lead_id),
        # Never the name, phone or email: those are the lead, and they live in
        # the database where tenant isolation applies to them.
        has_email=bool(payload.email),
        has_course_interest=bool(payload.course_interest),
    )
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={"status": "received"},
        headers=_widget_cors(),
    )
