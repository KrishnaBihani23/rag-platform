"""Redis fixed-window counters for login and resend-verification throttling.

Fixed window (not sliding) on purpose: one INCR plus one EXPIRE per attempt, no
sorted sets to trim, and the worst case - a burst straddling a window boundary -
is bounded at 2x the limit, which is fine for a brute-force guard.

Only FAILED logins are counted, so a legitimate user is never locked out by their
own successful activity.
"""

from __future__ import annotations

from dataclasses import dataclass

from redis.asyncio import Redis

from app.core import redis as redis_module

LOGIN_WINDOW_SECONDS = 15 * 60
MAX_FAILED_LOGINS_PER_EMAIL = 5
MAX_FAILED_LOGINS_PER_IP = 20

RESEND_WINDOW_SECONDS = 60 * 60
MAX_RESEND_PER_EMAIL = 3

# Signup creates a tenant, a user, a subscription, a knowledge base and a bot, so
# an unthrottled endpoint is a cheap way to fill the database. Per IP only: there
# is no account to key on yet, and keying on email would let one attacker burn
# through unlimited addresses.
SIGNUP_WINDOW_SECONDS = 60 * 60
MAX_SIGNUPS_PER_IP = 5

# Every playground message costs an embedding call, a cross-encoder pass and a
# chat completion, so an unthrottled loop spends real money on the tenant's own
# plan. Per USER rather than per tenant: a shared tenant limit would let one
# member lock out their colleagues, and the account is already authenticated so
# there is a stable id to key on. 30/minute is far above human typing speed and
# far below what a script can do.
PLAYGROUND_WINDOW_SECONDS = 60
MAX_PLAYGROUND_MESSAGES_PER_MINUTE = 30


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    scope: str | None = None


def _client() -> Redis:
    """Resolved through the module, not imported directly, so tests can swap in a
    client bound to their own event loop (a connection pool belongs to the loop
    that created it)."""
    return redis_module.redis_client


async def _count(key: str) -> int:
    value = await _client().get(key)
    return int(value) if value is not None else 0


async def _increment(key: str, window_seconds: int) -> int:
    pipe = _client().pipeline()
    pipe.incr(key)
    pipe.expire(key, window_seconds)
    results = await pipe.execute()
    return int(results[0])


def _email_key(email: str) -> str:
    return f"ratelimit:login:email:{email.strip().lower()}"


def _ip_key(ip: str) -> str:
    return f"ratelimit:login:ip:{ip}"


def _resend_key(email: str) -> str:
    return f"ratelimit:resend:email:{email.strip().lower()}"


def _signup_key(ip: str) -> str:
    return f"ratelimit:signup:ip:{ip}"


def _playground_key(user_id: str) -> str:
    return f"ratelimit:playground:user:{user_id}"


async def check_login_allowed(email: str, ip: str | None) -> RateLimitDecision:
    """Checked BEFORE verifying the password, so a locked-out attacker cannot
    keep guessing, and so the response never reveals whether the guess was
    close."""
    if await _count(_email_key(email)) >= MAX_FAILED_LOGINS_PER_EMAIL:
        return RateLimitDecision(allowed=False, scope="email")
    if ip and await _count(_ip_key(ip)) >= MAX_FAILED_LOGINS_PER_IP:
        return RateLimitDecision(allowed=False, scope="ip")
    return RateLimitDecision(allowed=True)


async def record_failed_login(email: str, ip: str | None) -> None:
    await _increment(_email_key(email), LOGIN_WINDOW_SECONDS)
    if ip:
        await _increment(_ip_key(ip), LOGIN_WINDOW_SECONDS)


async def clear_login_failures(email: str, ip: str | None) -> None:
    keys = [_email_key(email)] + ([_ip_key(ip)] if ip else [])
    await _client().delete(*keys)


async def check_resend_allowed(email: str) -> RateLimitDecision:
    if await _count(_resend_key(email)) >= MAX_RESEND_PER_EMAIL:
        return RateLimitDecision(allowed=False, scope="email")
    return RateLimitDecision(allowed=True)


async def record_resend(email: str) -> None:
    await _increment(_resend_key(email), RESEND_WINDOW_SECONDS)


async def check_signup_allowed(ip: str | None) -> RateLimitDecision:
    """Unlike login, SUCCESSFUL signups are counted too - the thing being limited
    is account creation itself, not guessing."""
    if ip and await _count(_signup_key(ip)) >= MAX_SIGNUPS_PER_IP:
        return RateLimitDecision(allowed=False, scope="ip")
    return RateLimitDecision(allowed=True)


async def record_signup(ip: str | None) -> None:
    if ip:
        await _increment(_signup_key(ip), SIGNUP_WINDOW_SECONDS)


async def check_playground_allowed(user_id: str) -> RateLimitDecision:
    """Counts BEFORE the work, and counts every accepted message.

    Unlike login, what is being limited is spend rather than guessing, so a
    successful message counts exactly as much as a failed one - it cost the same.
    """
    if await _count(_playground_key(user_id)) >= MAX_PLAYGROUND_MESSAGES_PER_MINUTE:
        return RateLimitDecision(allowed=False, scope="user")
    return RateLimitDecision(allowed=True)


async def record_playground_message(user_id: str) -> None:
    await _increment(_playground_key(user_id), PLAYGROUND_WINDOW_SECONDS)
