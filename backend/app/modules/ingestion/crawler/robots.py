"""robots.txt, fetched through safe_fetch and parsed with protego.

protego rather than the stdlib's urllib.robotparser: the stdlib parser ignores
wildcard patterns and Crawl-delay, both of which are near-universal in real
robots.txt files. Ignoring Crawl-delay in particular is the difference between a
polite crawler and one that gets our address blocked.

A missing or unreadable robots.txt means "crawl allowed" - that is the convention,
and treating a 404 as a blanket Disallow would make most small sites uncrawlable.
A 401/403 on robots.txt itself, however, means the site is gated, so we stay out.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx
import structlog
from protego import Protego

from app.core.config import Settings, get_settings
from app.modules.ingestion.crawler.safe_fetch import FetchError, UnsafeUrl, fetch

logger = structlog.get_logger(__name__)

# robots.txt is plain text, and tiny. A megabyte of it is already absurd.
MAX_ROBOTS_BYTES = 1024 * 1024


@dataclass
class RobotsPolicy:
    """What robots.txt allows us to do on one host."""

    user_agent: str
    sitemap_urls: list[str]
    crawl_delay: float
    _parser: Protego | None = None
    # True when robots.txt said nothing (missing, empty or unreadable).
    permissive_default: bool = False

    def can_fetch(self, url: str) -> bool:
        if self._parser is None:
            return True
        return bool(self._parser.can_fetch(url, self.user_agent))


def robots_url_for(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, "/robots.txt", "", ""))


async def load_robots(
    client: httpx.AsyncClient, site_url: str, settings: Settings | None = None
) -> RobotsPolicy:
    """Fetches and parses robots.txt for the host of `site_url`."""
    config = settings or get_settings()
    agent = config.crawler_user_agent
    target = robots_url_for(site_url)

    try:
        result = await fetch(
            client,
            target,
            settings=config,
            # robots.txt is text/plain; some servers mislabel it. Accept anything.
            allowed_content_types=None,
            max_bytes=MAX_ROBOTS_BYTES,
            # robots.txt belongs to the host being crawled.
            allow_private_host=True,
        )
    except (FetchError, UnsafeUrl) as exc:
        logger.info("robots_unavailable", url=target, reason=getattr(exc, "reason", "error"))
        return RobotsPolicy(
            user_agent=agent,
            sitemap_urls=[],
            crawl_delay=config.crawler_min_delay_seconds,
            permissive_default=True,
        )

    if result.status_code in (401, 403):
        # The site is telling us even its rules are private. Respect that.
        logger.info("robots_forbidden", url=target, status=result.status_code)
        parser = Protego.parse("User-agent: *\nDisallow: /")
        return RobotsPolicy(
            user_agent=agent,
            sitemap_urls=[],
            crawl_delay=config.crawler_min_delay_seconds,
            _parser=parser,
        )

    if result.status_code != 200 or not result.content.strip():
        return RobotsPolicy(
            user_agent=agent,
            sitemap_urls=[],
            crawl_delay=config.crawler_min_delay_seconds,
            permissive_default=True,
        )

    try:
        parser = Protego.parse(result.content.decode("utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001 - a malformed robots.txt is not fatal
        logger.warning("robots_unparseable", url=target, error=str(exc))
        return RobotsPolicy(
            user_agent=agent,
            sitemap_urls=[],
            crawl_delay=config.crawler_min_delay_seconds,
            permissive_default=True,
        )

    declared_delay = parser.crawl_delay(agent)
    # The configured minimum is a FLOOR, not a default: a site asking for 10s gets
    # 10s, a site asking for 0.1s still gets our minimum.
    delay = max(float(declared_delay or 0.0), config.crawler_min_delay_seconds)

    sitemaps = [str(url) for url in (parser.sitemaps or [])]

    logger.info(
        "robots_loaded",
        url=target,
        crawl_delay=delay,
        sitemaps=len(sitemaps),
    )
    return RobotsPolicy(
        user_agent=agent,
        sitemap_urls=sitemaps,
        crawl_delay=delay,
        _parser=parser,
    )
