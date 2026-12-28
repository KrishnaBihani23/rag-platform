"""Sitemap discovery and parsing.

Two deliberate constraints:

* The XML is parsed with defusedxml. A sitemap is attacker-influenced input, and
  stock ElementTree will happily expand a billion-laughs entity bomb or resolve an
  external entity pointing at /etc/passwd. defusedxml refuses both.
* No library fetches anything. Several sitemap libraries take a URL and download
  it with their own HTTP client, which would walk straight past every SSRF check -
  so this module takes BYTES and the caller does the fetching through safe_fetch.

Gzipped sitemaps are decompressed with an explicit output cap: a 20 KB .xml.gz can
expand to gigabytes, and "it decompressed until we ran out of memory" is a denial
of service that costs the attacker nothing.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Final

import httpx
import structlog
from defusedxml import ElementTree as SafeElementTree

from app.core.config import Settings, get_settings
from app.modules.ingestion.crawler.safe_fetch import FetchError, UnsafeUrl, fetch
from app.modules.ingestion.crawler.urls import normalize_url

logger = structlog.get_logger(__name__)

# Decompressed size cap for a gzipped sitemap.
MAX_DECOMPRESSED_BYTES: Final[int] = 20 * 1024 * 1024
# How many sitemap documents (index children included) to read per crawl.
MAX_SITEMAP_DOCUMENTS: Final[int] = 50
# Conventional locations to try when robots.txt names none.
DEFAULT_SITEMAP_PATHS: Final[tuple[str, ...]] = ("/sitemap.xml", "/sitemap_index.xml")

_SITEMAP_NS: Final = "{http://www.sitemaps.org/schemas/sitemap/0.9}"


@dataclass(frozen=True)
class SitemapEntry:
    url: str
    lastmod: str | None = None


def decompress_if_needed(content: bytes, *, max_bytes: int = MAX_DECOMPRESSED_BYTES) -> bytes:
    """Gunzips `content` if it is gzipped, refusing to exceed `max_bytes`.

    Decompressed incrementally rather than with gzip.decompress, so a zip bomb is
    stopped at the cap instead of after it has already been allocated.
    """
    if not content.startswith(b"\x1f\x8b"):
        return content

    # 16 + MAX_WBITS selects gzip framing rather than raw deflate.
    decompressor = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    out = decompressor.decompress(content, max_bytes + 1)
    if len(out) > max_bytes:
        raise FetchError("too_large", "This sitemap expands to more data than we will process.")
    return out


def parse_sitemap(content: bytes) -> tuple[list[SitemapEntry], list[str]]:
    """Returns (page entries, child sitemap URLs).

    A sitemap index contains <sitemap> children; a plain sitemap contains <url>
    children. Both shapes are handled here so the caller does not have to sniff.
    """
    content = decompress_if_needed(content)
    try:
        root = SafeElementTree.fromstring(content)
    except Exception as exc:  # noqa: BLE001 - malformed or hostile XML
        raise FetchError("invalid_sitemap", "This sitemap could not be read.") from exc

    tag = root.tag.replace(_SITEMAP_NS, "")

    if tag == "sitemapindex":
        children = [
            text.strip()
            for element in root.findall(f"{_SITEMAP_NS}sitemap") or root.findall("sitemap")
            if (text := _child_text(element, "loc"))
        ]
        return [], children

    entries: list[SitemapEntry] = []
    for element in root.findall(f"{_SITEMAP_NS}url") or root.findall("url"):
        loc = _child_text(element, "loc")
        if not loc:
            continue
        entries.append(SitemapEntry(url=loc.strip(), lastmod=_child_text(element, "lastmod")))
    return entries, []


def _child_text(element: object, name: str) -> str | None:
    found = element.find(f"{_SITEMAP_NS}{name}")  # type: ignore[attr-defined]
    if found is None:
        found = element.find(name)  # type: ignore[attr-defined]
    if found is None or found.text is None:
        return None
    return str(found.text).strip() or None


async def discover_sitemap_entries(
    client: httpx.AsyncClient,
    site_url: str,
    robots_sitemaps: list[str],
    settings: Settings | None = None,
) -> list[SitemapEntry]:
    """Every page a sitemap names, following index files one level at a time.

    Breadth-first with a hard document cap: a sitemap index may point at another
    index, and a cycle between two of them would otherwise never terminate.
    """
    config = settings or get_settings()

    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(site_url)
    defaults = [
        urlunsplit((parts.scheme, parts.netloc, path, "", "")) for path in DEFAULT_SITEMAP_PATHS
    ]

    queue: list[str] = []
    for candidate in [*robots_sitemaps, *defaults]:
        normalized = normalize_url(candidate)
        if normalized not in queue:
            queue.append(normalized)

    seen: set[str] = set()
    entries: dict[str, SitemapEntry] = {}
    documents_read = 0

    while queue and documents_read < MAX_SITEMAP_DOCUMENTS:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)

        try:
            result = await fetch(
                client,
                current,
                settings=config,
                # Sitemaps are XML, sometimes served as text/plain or octet-stream.
                allowed_content_types=None,
                allow_private_host=True,
            )
        except (FetchError, UnsafeUrl) as exc:
            logger.info("sitemap_unavailable", url=current, reason=getattr(exc, "reason", "error"))
            continue

        if result.status_code != 200 or not result.content.strip():
            continue

        documents_read += 1
        try:
            page_entries, children = parse_sitemap(result.content)
        except FetchError as exc:
            logger.info("sitemap_invalid", url=current, reason=exc.reason)
            continue

        for entry in page_entries:
            normalized = normalize_url(entry.url)
            # First mention wins, so an index child cannot overwrite a lastmod.
            entries.setdefault(normalized, SitemapEntry(normalized, entry.lastmod))

        for child in children:
            normalized = normalize_url(child)
            if normalized not in seen:
                queue.append(normalized)

    logger.info("sitemap_discovery_done", documents=documents_read, entries=len(entries))
    return list(entries.values())
