"""Abuse and cost protection for the public widget.

EVERY ONE OF THESE IS CHECKED BEFORE THE MODEL IS CALLED. That ordering is the
whole point: the thing being protected is the tenant's money, and a limit
enforced after the completion has already been paid for protects nothing.

Four layers, because each catches something the others miss:

* per visitor - one person hammering the box, or a loop in a page script
* per IP - one attacker cycling visitor ids, which is trivial to do since the
  visitor id is generated client-side and is not a secret
* per bot - a busy site, or a distributed attack that stays under both of the
  above
* per tenant per month - the plan's own ceiling, which is the only one the
  customer is actually billed against

Fixed windows, as in auth.ratelimit: one INCR and one EXPIRE per check, nothing
to trim, and the worst case - a burst straddling a boundary - is bounded at twice
the limit, which is fine for a spend guard.

THESE FAIL CLOSED. If Redis cannot be reached, the public endpoints return 503
with a message a visitor can read, and no model is called. That is a reversal of
the original decision, which failed OPEN on the reasoning that the per-tenant
monthly quota is enforced against the database anyway.

The reasoning was wrong about what the limits protect. /w/v1/chat is
UNAUTHENTICATED - it is reachable by anyone who can read a site key out of a
public page's HTML - and the per-visitor, per-IP and per-bot limits are the only
thing standing between that and a paid completion per request. The monthly quota
bounds the total, but it bounds it at the customer's whole monthly allowance,
which an attacker can spend in minutes. A Redis outage is measured in minutes and
is visible on a dashboard; an exhausted month of somebody's plan is not
recoverable at all.

The dashboard's own rate limits keep their existing behaviour. Those sit behind
a session cookie, so an outage there costs a signed-in customer their own quota,
and locking them out of their own product to protect them from themselves is the
worse trade.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

import structlog
from redis.asyncio import Redis

from app.core import redis as redis_module
from app.core.config import get_settings

logger = structlog.get_logger(__name__)

# --- the numbers -----------------------------------------------------------
# A person types a few questions a minute. Ten is well clear of that and well
# under what a script does.
VISITOR_MESSAGES_PER_MINUTE = 10
VISITOR_MESSAGES_PER_DAY = 60
# Higher than the per-visitor limit because a school or an office shares one
# address, and locking out a whole campus would be worse than the spend.
IP_MESSAGES_PER_MINUTE = 30
# Session creation is cheap but not free - it signs a token and writes an install
# event - and an unthrottled one is a way to probe which origins are allowed.
SESSIONS_PER_IP_PER_HOUR = 20
# Leads are the product's output, so this is low on purpose: three genuine
# enquiries from one browser in a day is already generous, and a form that can
# be submitted indefinitely is a spam sink.
LEADS_PER_VISITOR_PER_DAY = 3

MINUTE = 60
HOUR = 60 * 60
DAY = 24 * 60 * 60


@dataclass(frozen=True)
class LimitDecision:
    allowed: bool
    # Which limit refused, for the log and for the error payload. Never a count:
    # telling a caller how close they are is telling them how to pace an attack.
    scope: str | None = None
    retry_after_seconds: int | None = None


ALLOWED = LimitDecision(allowed=True)


def _client() -> Redis:
    """Resolved through the module so tests can swap in a loop-bound client."""
    return redis_module.redis_client


def _minute_stamp() -> str:
    """The current fixed window. A function so tests can pin it: a test whose
    requests straddle a minute rollover would otherwise see its counter reset."""
    return datetime.now(UTC).strftime("%Y%m%d%H%M")


class LimitBackendUnavailable(RuntimeError):
    """Redis could not be reached, so no limit could be enforced.

    Raised rather than swallowed: the caller has to decide, and on a public
    endpoint the only safe decision is to refuse. A bool cannot carry "I do not
    know", and "I do not know" is precisely the state that used to be reported as
    "allowed".
    """


# What the visitor sees. Not "rate limited" and not "internal error": neither is
# true, and neither tells them the useful thing, which is that waiting a minute
# is likely to work.
UNAVAILABLE_MESSAGE = "The assistant is unavailable right now. Please try again in a minute."


async def _hit(key: str, window: int, ceiling: int) -> bool:
    """Counts one event. True when it is within the ceiling.

    INCR then EXPIRE, and the expiry is set every time rather than only on the
    first increment: a key whose EXPIRE was lost to a restart would otherwise
    never expire and would lock a visitor out permanently.
    """
    try:
        pipe = _client().pipeline()
        pipe.incr(key)
        pipe.expire(key, window)
        count = int((await pipe.execute())[0])
    except Exception as exc:  # noqa: BLE001
        logger.warning("widget_limit_backend_unavailable", key=key, exc_info=True)
        raise LimitBackendUnavailable(str(exc)) from exc
    return count <= ceiling


def hash_ip(ip: str | None) -> str:
    """A salted hash. The raw address is never stored or used as a key."""
    if not ip:
        return "unknown"
    salt = get_settings().widget_ip_salt
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:32]


async def check_session_creation(ip_hash: str) -> LimitDecision:
    if await _hit(f"w:session:ip:{ip_hash}", HOUR, SESSIONS_PER_IP_PER_HOUR):
        return ALLOWED
    return LimitDecision(allowed=False, scope="ip_sessions", retry_after_seconds=HOUR)


async def check_message(*, visitor_id: str, ip_hash: str, bot_id: UUID) -> LimitDecision:
    """All four per-request limits, cheapest and most specific first.

    Each is counted even when an earlier one has already refused, because a
    refused attempt is still an attempt and an attacker who learns which limit
    they hit learns how to stay under it.
    """
    settings = get_settings()
    minute = _minute_stamp()

    within_visitor_minute = await _hit(
        f"w:msg:v:{visitor_id}:{minute}", MINUTE, VISITOR_MESSAGES_PER_MINUTE
    )
    within_visitor_day = await _hit(f"w:msg:vd:{visitor_id}", DAY, VISITOR_MESSAGES_PER_DAY)
    within_ip = await _hit(f"w:msg:ip:{ip_hash}:{minute}", MINUTE, IP_MESSAGES_PER_MINUTE)
    within_bot = await _hit(
        f"w:msg:b:{bot_id}:{minute}", MINUTE, settings.widget_bot_messages_per_minute
    )

    if not within_visitor_minute:
        return LimitDecision(allowed=False, scope="visitor_minute", retry_after_seconds=MINUTE)
    if not within_visitor_day:
        return LimitDecision(allowed=False, scope="visitor_day", retry_after_seconds=DAY)
    if not within_ip:
        return LimitDecision(allowed=False, scope="ip_minute", retry_after_seconds=MINUTE)
    if not within_bot:
        return LimitDecision(allowed=False, scope="bot_minute", retry_after_seconds=MINUTE)
    return ALLOWED


async def check_lead(visitor_id: str) -> LimitDecision:
    if await _hit(f"w:lead:v:{visitor_id}", DAY, LEADS_PER_VISITOR_PER_DAY):
        return ALLOWED
    return LimitDecision(allowed=False, scope="visitor_leads", retry_after_seconds=DAY)


# --- the monthly quota -----------------------------------------------------


async def messages_this_month(session: object, tenant_id: UUID) -> int:
    """Assistant messages this calendar month, from the database.

    Counted against the database rather than a Redis counter on purpose: this is
    the number the customer is billed against, and a counter lost to an eviction
    would silently hand out free capacity. The (tenant_id, created_at) index
    added in Part 0 of days 12-14 is what makes this cheap.
    """
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.modules.generation.models import Message

    assert isinstance(session, AsyncSession)
    start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    count = await session.scalar(
        select(func.count(Message.id)).where(
            Message.tenant_id == tenant_id,
            Message.role == "assistant",
            Message.created_at >= start,
        )
    )
    return int(count or 0)


async def check_monthly_quota(session: object, tenant_id: UUID) -> LimitDecision:
    """Whether this tenant has messages left in their plan this month."""
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.modules.billing.models import Plan, Subscription

    assert isinstance(session, AsyncSession)
    limits = await session.scalar(
        select(Plan.limits).join(Subscription, Subscription.plan_id == Plan.id).limit(1)
    )
    ceiling = None
    if isinstance(limits, dict):
        value = limits.get("max_messages_per_month")
        if isinstance(value, int) and not isinstance(value, bool):
            ceiling = value
    if ceiling is None:
        return ALLOWED

    used = await messages_this_month(session, tenant_id)
    if used < ceiling:
        return ALLOWED
    logger.warning("widget_quota_exceeded", tenant_id=str(tenant_id), used=used, ceiling=ceiling)
    return LimitDecision(allowed=False, scope="monthly_quota")
