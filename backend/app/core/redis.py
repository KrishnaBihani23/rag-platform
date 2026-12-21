"""Redis client, shared by the API (readiness checks) and workers (Celery broker)."""

from __future__ import annotations

from redis.asyncio import Redis

from app.core.config import get_settings

_settings = get_settings()

redis_client: Redis = Redis.from_url(_settings.redis_url, decode_responses=True)


async def check_redis_connection() -> bool:
    """Lightweight readiness check: PING."""
    try:
        return bool(await redis_client.ping())
    except Exception:  # noqa: BLE001 - readiness check must never raise
        return False
