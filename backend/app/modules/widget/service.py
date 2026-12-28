"""Turning a site key into a bot, before any tenant context exists.

The widget's one bootstrapping problem: a public request arrives carrying a site
key and nothing else, and every tenant-owned table is behind RLS that needs a
tenant id already set. `resolve_site_key()` is the narrow SECURITY DEFINER
function that breaks that circle - it returns (tenant_id, bot_id, status) and
nothing else, so even if it were called with an attacker's input the most it can
leak is whether a site key exists.

Everything after resolution runs inside `tenant_session` for the resolved tenant.
That is what makes "a token for tenant A cannot touch tenant B" true by
construction rather than by each handler remembering to check.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import async_session_factory
from app.core.tenancy import tenant_session
from app.modules.widget.config import WidgetConfig
from app.modules.widget.origins import AllowedOrigin, normalise_entry

logger = structlog.get_logger(__name__)

# A bot a customer has not published yet. Reachable from the dashboard preview
# and nowhere else.
STATUS_DRAFT = "draft"
STATUS_LIVE = "live"
STATUS_DISABLED = "disabled"


class UnknownBot(Exception):
    """No bot for this site key, or one its owner has disabled. A 404 either
    way: whether a disabled bot exists is not a public fact."""


class BotNotLive(Exception):
    """A draft bot, asked for by a public page rather than the preview."""


@dataclass(frozen=True)
class ResolvedBot:
    tenant_id: UUID
    bot_id: UUID
    kb_id: UUID
    status: str
    name: str
    institute_name: str
    config: WidgetConfig
    allowed: list[AllowedOrigin]
    # The raw stored strings, for the dashboard to echo back unchanged.
    allowed_raw: list[str]


async def _resolve_key(session: AsyncSession, site_key: str) -> tuple[UUID, UUID, str]:
    row = (
        await session.execute(
            text("SELECT tenant_id, bot_id, status FROM resolve_site_key(:k)"),
            {"k": site_key},
        )
    ).first()
    if row is None:
        raise UnknownBot(site_key)
    return UUID(str(row[0])), UUID(str(row[1])), str(row[2])


async def resolve(site_key: str) -> ResolvedBot:
    """The bot behind a site key, with its config and allowed origins.

    Two steps on purpose: the narrow function first, then a normal tenant-scoped
    read. Reading the bot's config through a SECURITY DEFINER function would mean
    widening that function, and it is the one piece of the schema that is allowed
    to see across tenants.
    """
    key = (site_key or "").strip()
    if not key:
        raise UnknownBot("empty")

    async with async_session_factory() as session:
        tenant_id, bot_id, status = await _resolve_key(session, key)

    if status == STATUS_DISABLED:
        raise UnknownBot(key)

    from sqlalchemy import select

    from app.modules.tenants.models import Bot, Tenant

    async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
        bot = await session.scalar(select(Bot).where(Bot.id == bot_id))
        if bot is None:
            raise UnknownBot(key)
        tenant = await session.scalar(select(Tenant).where(Tenant.id == tenant_id))
        institute_name = tenant.name if tenant else bot.name

        raw_domains = [d for d in (bot.allowed_domains or []) if d]
        allowed: list[AllowedOrigin] = []
        for entry in raw_domains:
            try:
                allowed.append(normalise_entry(entry))
            except Exception:  # noqa: BLE001
                # A stored entry that no longer validates is skipped rather than
                # failing the whole resolution: one bad row must not take a
                # working chatbot off every other page of the site.
                logger.warning("widget_allowed_domain_unparsable", bot_id=str(bot_id), entry=entry)

        return ResolvedBot(
            tenant_id=tenant_id,
            bot_id=bot_id,
            kb_id=bot.kb_id,
            status=status,
            name=bot.name,
            institute_name=institute_name,
            config=WidgetConfig.from_stored(dict(bot.config or {})),
            allowed=allowed,
            allowed_raw=raw_domains,
        )


async def record_install_event(tenant_id: UUID, bot_id: UUID, origin: str) -> None:
    """Notes that a session was created from this origin, at most hourly.

    Backs the dashboard's "Check installation" indicator, whose question is "is
    the snippet live on www.theirsite.com?" - a last-seen timestamp, not a log of
    every visitor. Hourly because a busy site would otherwise write a row per
    page view for information that changes once.
    """
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select

    from app.modules.widget.models import WidgetSessionEvent

    cutoff = datetime.now(UTC) - timedelta(hours=1)
    try:
        async with tenant_session(tenant_id, session_factory=async_session_factory) as session:
            recent = await session.scalar(
                select(WidgetSessionEvent.id).where(
                    WidgetSessionEvent.bot_id == bot_id,
                    WidgetSessionEvent.origin == origin,
                    WidgetSessionEvent.created_at >= cutoff,
                )
            )
            if recent is not None:
                return
            session.add(WidgetSessionEvent(tenant_id=tenant_id, bot_id=bot_id, origin=origin))
    except Exception:  # noqa: BLE001
        # An install-check row is diagnostics. Losing one must never cost a
        # visitor their chat session.
        logger.warning("widget_install_event_failed", bot_id=str(bot_id), exc_info=True)
