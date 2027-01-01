"""The dashboard side of the widget: settings, logo, install check, preview, leads.

Cookie-authenticated like the rest of /api/v1, and therefore behind the CSRF
origin check - which is the point of keeping this separate from the public
/w/v1 surface. Everything that configures the widget lives here; everything a
visitor can reach lives there.

ROLES. Owner and admin may change the widget and export leads. Every member may
read the settings and use the preview, because the preview is a chat and the
playground already allows any member to chat. A viewer sees leads with the phone
number masked: they can tell the team is getting enquiries without being handed
every visitor's number.
"""

from __future__ import annotations

import csv
import io
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.tenancy import tenant_session
from app.modules.auth.deps import Principal, TenantDb, TenantPrincipal, require_role
from app.modules.auth.models import AppUser
from app.modules.generation.models import Message
from app.modules.ingestion.models import Document
from app.modules.ingestion.storage import get_file_storage
from app.modules.tenants.models import Bot, Tenant
from app.modules.widget import tokens
from app.modules.widget.config import WidgetConfig
from app.modules.widget.models import Lead, WidgetSessionEvent
from app.modules.widget.origins import InvalidOrigin, normalise_entries

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["widget-dashboard"])
assets_router = APIRouter(prefix="/w/v1", tags=["widget"])

WRITE_ROLES = ("owner", "admin")
WriterPrincipal = Annotated[Principal, Depends(require_role(*WRITE_ROLES))]

# Read by the answer pipeline, not edited by the widget settings form.
FORM_UNOWNED_KEYS = {"fallback_message", "tone"}
MAX_LOGO_BYTES = 500 * 1024
# Decoded size, not file size: a 400 KB PNG can declare a 30000x30000 canvas and
# allocate gigabytes when decoded. Checked BEFORE decoding.
MAX_LOGO_PIXELS = 4096 * 4096
LOGO_EDGE = 256
LOGO_FORMATS = {"PNG", "JPEG", "WEBP"}
ASSET_PREFIX = "widget-assets"
_ASSET_RE = re.compile(r"^[0-9a-f]{32}\.png$")


# --- payloads ----------------------------------------------------------------


class WidgetSettings(BaseModel):
    """What the Settings tab reads and writes."""

    config: WidgetConfig
    allowed_domains: list[str] = Field(default_factory=list)
    status: Literal["draft", "live"]


class WidgetSettingsResponse(WidgetSettings):
    bot_id: UUID
    # The knowledge base this bot answers from. Returned so the Settings tab can
    # read and set answer strictness, which is calibrated per knowledge base
    # rather than per bot - the thresholds are a property of the corpus.
    kb_id: UUID
    site_key: str
    institute_name: str
    snippet: str
    # Where assets such as the logo are served from, so the dashboard can show
    # them without guessing a port from its own address.
    widget_origin: str
    # The default consent wording, so the form can show what an empty field means.
    default_consent_text: str


class InstallEntry(BaseModel):
    origin: str
    last_seen_at: datetime | None


class LeadResponse(BaseModel):
    id: UUID
    name: str
    phone: str
    email: str | None
    course_interest: str | None
    page_url: str | None
    question_before: str | None
    created_at: datetime


class LeadPage(BaseModel):
    items: list[LeadResponse]
    total: int
    limit: int
    offset: int


# --- helpers --------------------------------------------------------------------


def _snippet(site_key: str) -> str:
    settings = get_settings()
    return (
        f'<script src="{settings.widget_origin.rstrip("/")}/w/loader.js" '
        f'data-site-key="{site_key}" async></script>'
    )


async def _require_bot(db: Any, bot_id: UUID) -> Bot:
    bot: Bot | None = await db.scalar(select(Bot).where(Bot.id == bot_id))
    if bot is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Bot not found.")
    return bot


def mask_phone(phone: str) -> str:
    """98XXXXXX10: enough to recognise, not enough to call.

    Applied for the viewer role. A viewer can see that enquiries are arriving
    without being handed every visitor's number.
    """
    digits = phone or ""
    if len(digits) < 5:
        return "X" * len(digits)
    return digits[:2] + "X" * (len(digits) - 4) + digits[-2:]


def _csv_safe(value: str | None) -> str:
    """Neutralises spreadsheet formula injection.

    A lead's name is typed by a stranger and the export is opened in Excel by an
    institute's staff. A name of =HYPERLINK(...) would execute there. Prefixing
    an apostrophe makes the spreadsheet treat the cell as text.
    """
    text = value or ""
    if text[:1] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + text
    return text


# --- settings ---------------------------------------------------------------------


@router.get("/bots/{bot_id}/widget")
async def get_widget_settings(
    bot_id: UUID, principal: TenantPrincipal, db: TenantDb
) -> WidgetSettingsResponse:
    del principal
    bot = await _require_bot(db, bot_id)
    tenant = await db.scalar(select(Tenant).where(Tenant.id == bot.tenant_id))
    institute = tenant.name if tenant else bot.name
    config = WidgetConfig.from_stored(dict(bot.config or {}))

    return WidgetSettingsResponse(
        bot_id=bot.id,
        kb_id=bot.kb_id,
        site_key=bot.site_key,
        institute_name=institute,
        config=config,
        allowed_domains=list(bot.allowed_domains or []),
        status="live" if bot.status == "live" else "draft",
        snippet=_snippet(bot.site_key),
        widget_origin=get_settings().widget_origin.rstrip("/"),
        default_consent_text=f"I agree that {institute} may contact me about admissions.",
    )


@router.put("/bots/{bot_id}/widget")
async def update_widget_settings(
    bot_id: UUID, payload: WidgetSettings, principal: WriterPrincipal
) -> WidgetSettingsResponse:
    """Saves the widget's settings, validating every part of them.

    Switching to Live is the one transition with preconditions: a verified email
    and at least one indexed document. A bot published with no knowledge answers
    every question with "I don't have that information", which is worse than not
    being there; and an unverified account publishing a public chat that spends
    quota is the abuse path this closes.
    """
    assert principal.tenant_id is not None

    try:
        entries = normalise_entries(payload.allowed_domains)
    except InvalidOrigin as exc:
        raise AppError(status.HTTP_422_UNPROCESSABLE_ENTITY, "invalid_domain", str(exc)) from exc
    canonical = [entry.canonical for entry in entries]

    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        bot = await _require_bot(session, bot_id)

        if payload.status == "live" and bot.status != "live":
            user = await session.scalar(select(AppUser).where(AppUser.id == principal.user_id))
            if user is None or user.email_verified_at is None:
                raise AppError(
                    status.HTTP_409_CONFLICT,
                    "email_not_verified",
                    "Please verify your email address before publishing your chatbot. "
                    "We sent you a link when you signed up.",
                )
            indexed = await session.scalar(
                select(func.count(Document.id)).where(
                    Document.kb_id == bot.kb_id,
                    Document.status == "indexed",
                    Document.deleted_at.is_(None),
                    Document.enabled.is_(True),
                )
            )
            if not indexed:
                raise AppError(
                    status.HTTP_409_CONFLICT,
                    "no_documents",
                    "Add at least one file or website and wait for it to finish "
                    "processing before publishing your chatbot.",
                )
            if not canonical:
                raise AppError(
                    status.HTTP_409_CONFLICT,
                    "no_allowed_domains",
                    "Add the address of your website before publishing, so the "
                    "chatbot knows where it is allowed to appear.",
                )

        # Merged over the stored config, and with the keys this form does NOT own
        # excluded from what is written. WidgetConfig carries fallback_message and
        # tone so there is one schema per bot, but their defaults are None - and
        # merging a default over a stored value would silently reset a customer's
        # custom "I don't have that information" message every time they changed
        # a colour.
        merged = {
            **dict(bot.config or {}),
            **payload.config.model_dump(exclude=FORM_UNOWNED_KEYS),
        }
        bot.config = merged
        bot.allowed_domains = canonical
        bot.status = payload.status
        await session.flush()

        tenant = await session.scalar(select(Tenant).where(Tenant.id == bot.tenant_id))
        institute = tenant.name if tenant else bot.name
        site_key = bot.site_key
        saved_status = bot.status
        kb_id = bot.kb_id

    logger.info(
        "widget_settings_saved",
        tenant_id=str(principal.tenant_id),
        bot_id=str(bot_id),
        status=saved_status,
        domains=len(canonical),
    )
    return WidgetSettingsResponse(
        bot_id=bot_id,
        kb_id=kb_id,
        site_key=site_key,
        institute_name=institute,
        config=WidgetConfig.from_stored(merged),
        allowed_domains=canonical,
        status="live" if saved_status == "live" else "draft",
        snippet=_snippet(site_key),
        widget_origin=get_settings().widget_origin.rstrip("/"),
        default_consent_text=f"I agree that {institute} may contact me about admissions.",
    )


# --- logo -------------------------------------------------------------------------


@router.post("/bots/{bot_id}/widget/logo")
async def upload_logo(
    bot_id: UUID,
    principal: WriterPrincipal,
    file: Annotated[UploadFile, File()],
) -> dict[str, str]:
    """Accepts a logo, re-encodes it, and returns its public path.

    RE-ENCODED, never stored as uploaded. Decoding and re-saving does three
    things at once: strips EXIF and any embedded payloads, proves the bytes are
    really an image, and normalises everything to a small PNG. A file named
    logo.png that is actually an HTML document never reaches storage.
    """
    from PIL import Image, UnidentifiedImageError

    assert principal.tenant_id is not None

    # Read one byte past the limit: that is how an oversize file is told apart
    # from one that is exactly at it, without trusting Content-Length.
    raw = await file.read(MAX_LOGO_BYTES + 1)
    if len(raw) > MAX_LOGO_BYTES:
        raise AppError(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "logo_too_large",
            "The logo must be smaller than 500 KB.",
        )

    try:
        probe = Image.open(io.BytesIO(raw))
        # Size is known from the header, before any pixel is decoded.
        width, height = probe.size
        if width * height > MAX_LOGO_PIXELS:
            raise AppError(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "logo_dimensions",
                "That image is too large. Please use one under 4000 pixels wide.",
            )
        if probe.format not in LOGO_FORMATS:
            raise AppError(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "logo_format",
                "Please upload a PNG, JPG or WebP image.",
            )
        opened = Image.open(io.BytesIO(raw))
        opened.load()  # type: ignore[no-untyped-call]
        image: Image.Image = opened
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise AppError(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "logo_format",
            "Please upload a PNG, JPG or WebP image.",
        ) from exc

    # A fresh image built from pixel data: nothing from the original container
    # - metadata, ICC profile, trailing bytes - is carried across.
    image = image.convert("RGBA")
    image.thumbnail((LOGO_EDGE, LOGO_EDGE))
    clean = Image.new("RGBA", image.size)
    clean.putdata(list(image.getdata()))

    asset_id = f"{uuid4().hex}.png"
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        clean.save(handle, format="PNG", optimize=True)
        temp_path = Path(handle.name)
    get_file_storage().put_file(f"{ASSET_PREFIX}/{asset_id}", temp_path)

    path = f"/w/v1/assets/{asset_id}"
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        bot = await _require_bot(session, bot_id)
        bot.config = {**dict(bot.config or {}), "logo_url": path}

    logger.info("widget_logo_uploaded", bot_id=str(bot_id), bytes=len(raw))
    return {"logo_url": path}


@assets_router.get("/assets/{asset}")
async def widget_asset(asset: str) -> Response:
    """Serves an uploaded logo, publicly.

    Public by design - it is shown on a customer's website. Safe to leave open
    because the name is 128 bits of randomness and the file is a re-encoded PNG:
    there is nothing to enumerate and nothing in it but pixels.
    """
    if not _ASSET_RE.match(asset):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    storage = get_file_storage()
    key = f"{ASSET_PREFIX}/{asset}"
    if not storage.exists(key):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    with storage.open(key) as handle:
        body = handle.read()
    return Response(
        content=body,
        media_type="image/png",
        headers={
            "Cache-Control": "public, max-age=86400",
            "X-Content-Type-Options": "nosniff",
            # Loaded by the widget frame, which is on the widget origin.
            "Cross-Origin-Resource-Policy": "cross-origin",
        },
    )


# --- install check -----------------------------------------------------------------


@router.get("/bots/{bot_id}/widget/install")
async def install_status(
    bot_id: UUID, principal: TenantPrincipal, db: TenantDb
) -> list[InstallEntry]:
    """When a session was last created from each allowed address.

    The answer to "did I paste the snippet correctly?". An address that has never
    created a session is shown with no timestamp rather than omitted, so the
    customer sees the one they forgot.
    """
    del principal
    bot = await _require_bot(db, bot_id)
    rows = (
        await db.execute(
            select(WidgetSessionEvent.origin, func.max(WidgetSessionEvent.created_at))
            .where(WidgetSessionEvent.bot_id == bot_id)
            .group_by(WidgetSessionEvent.origin)
        )
    ).all()
    seen = {origin: last for origin, last in rows}
    return [
        InstallEntry(origin=domain, last_seen_at=seen.get(domain))
        for domain in (bot.allowed_domains or [])
    ]


# --- preview ------------------------------------------------------------------------


@router.post("/bots/{bot_id}/widget/preview-token")
async def preview_token(bot_id: UUID, principal: TenantPrincipal, db: TenantDb) -> dict[str, Any]:
    """A session token for the dashboard's own Preview tab.

    Issued to a cookie-authenticated member, which is what makes it safe to work
    for a DRAFT bot: the public session endpoint refuses drafts, and this one is
    the only way around that. Marked `preview`, so its conversations are stored as
    'playground' and do not pollute the widget's analytics.
    """
    bot = await _require_bot(db, bot_id)
    settings = get_settings()
    token, expires_at = tokens.issue(
        tenant_id=bot.tenant_id,
        bot_id=bot.id,
        visitor_id=f"preview-{principal.user_id.hex}",
        origin=settings.dashboard_origin,
        preview=True,
    )
    return {
        "token": token,
        "expires_at": expires_at.isoformat(),
        "visitor_id": f"preview-{principal.user_id.hex}",
        "api_base": settings.public_api_url,
        "widget_origin": settings.widget_origin,
        "site_key": bot.site_key,
    }


# --- leads --------------------------------------------------------------------------


async def _question_before(db: Any, lead: Lead) -> str | None:
    """The last thing the visitor asked before leaving their details.

    Tells the institute WHAT the person wanted, which is the difference between
    ringing back with "you enquired on our website" and ringing back with "you
    asked about the weekend batch fee".
    """
    if lead.conversation_id is None:
        return None
    question: str | None = await db.scalar(
        select(Message.content)
        .where(
            Message.conversation_id == lead.conversation_id,
            Message.role == "user",
            Message.created_at <= lead.created_at,
        )
        .order_by(Message.created_at.desc())
        .limit(1)
    )
    return question


@router.get("/leads")
async def list_leads(
    principal: TenantPrincipal,
    db: TenantDb,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> LeadPage:
    total = int(await db.scalar(select(func.count(Lead.id))) or 0)
    leads = (
        (
            await db.execute(
                select(Lead).order_by(Lead.created_at.desc()).limit(limit).offset(offset)
            )
        )
        .scalars()
        .all()
    )
    can_see_numbers = principal.role in WRITE_ROLES
    items = [
        LeadResponse(
            id=lead.id,
            name=lead.name,
            phone=lead.phone if can_see_numbers else mask_phone(lead.phone),
            email=lead.email if can_see_numbers else None,
            course_interest=lead.course_interest,
            page_url=lead.page_url,
            question_before=await _question_before(db, lead),
            created_at=lead.created_at,
        )
        for lead in leads
    ]
    return LeadPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/leads/export.csv")
async def export_leads(principal: WriterPrincipal) -> StreamingResponse:
    """Every lead as CSV. Owner and admin only - the full numbers are the
    product's output, and the viewer role deliberately cannot take them away."""
    assert principal.tenant_id is not None

    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        leads = (
            (await session.execute(select(Lead).order_by(Lead.created_at.desc()))).scalars().all()
        )
        questions = {lead.id: await _question_before(session, lead) for lead in leads}

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["Date", "Name", "Phone", "Email", "Course interest", "Question asked", "Page", "Consent"]
    )
    for lead in leads:
        writer.writerow(
            [
                lead.created_at.strftime("%Y-%m-%d %H:%M"),
                _csv_safe(lead.name),
                _csv_safe(lead.phone),
                _csv_safe(lead.email),
                _csv_safe(lead.course_interest),
                _csv_safe(questions.get(lead.id)),
                _csv_safe(lead.page_url),
                _csv_safe(lead.consent_text),
            ]
        )

    logger.info("leads_exported", tenant_id=str(principal.tenant_id), rows=len(leads))
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="leads.csv"'},
    )
