"""URL normalisation, site scope and filtering.

Normalisation exists because one page is reachable by many URLs, and every extra
form we treat as distinct is a wasted fetch, a duplicate chunk, and a duplicate
answer. `HTTP://Example.COM:80/a/?utm_source=x&b=2#top` and
`http://example.com/a/?b=2` are the same page.

Scope is "the same registrable domain", computed with tldextract's BUNDLED suffix
list - the fetch of that list is disabled, because a crawler whose scope rules
depend on a network call at import time will one day decide that
`example.co.uk` and `evil.co.uk` are the same site when the download fails.

Filtering is mostly about not wasting a customer's page budget: login pages, carts
and calendars are infinite and useless, and a crawler without trap detection will
spend all 500 pages on `/events/2027/03/14`.
"""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import tldextract

# No network, ever: the bundled snapshot is used as-is. suffix_list_urls=() turns
# off the fetch; a stale suffix list is a far smaller problem than a scope rule
# that changes behaviour when GitHub is unreachable.
_extract: Final = tldextract.TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True)

# Query parameters that identify a campaign, not a page.
_TRACKING_PARAMS: Final[frozenset[str]] = frozenset(
    {"gclid", "fbclid", "ref", "referrer", "msclkid", "igshid", "mkt_tok", "_ga", "yclid"}
)
_TRACKING_PREFIXES: Final[tuple[str, ...]] = ("utm_", "mc_", "pk_", "piwik_", "matomo_")

# Extensions we cannot read as a web page. PDFs and Word files are NOT here: they
# are handled as linked documents through the file pipeline.
_BINARY_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".svg",
        ".ico",
        ".bmp",
        ".tiff",
        ".avif",
        ".mp4",
        ".webm",
        ".avi",
        ".mov",
        ".wmv",
        ".flv",
        ".mkv",
        ".m4v",
        ".mp3",
        ".wav",
        ".ogg",
        ".flac",
        ".aac",
        ".m4a",
        ".zip",
        ".gz",
        ".tar",
        ".bz2",
        ".7z",
        ".rar",
        ".xz",
        ".exe",
        ".dmg",
        ".pkg",
        ".deb",
        ".rpm",
        ".msi",
        ".apk",
        ".css",
        ".js",
        ".mjs",
        ".map",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".json",
        ".rss",
        ".atom",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
    }
)

# Files we DO want, routed into the existing file pipeline.
DOCUMENT_EXTENSIONS: Final[frozenset[str]] = frozenset({".pdf", ".docx", ".doc"})

# Content types that mean "this is a file, not a page", whatever the URL said.
DOCUMENT_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "application/pdf",
        "application/x-pdf",
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
)


def looks_like_document_url(url: str) -> bool:
    """True when `url` is a document, including one hidden behind a viewer script.

    pict.edu publishes every PDF as `https://pict.edu/view.php?id=<name>.pdf`.
    The path extension is `.php`, so extension matching alone calls it a web page,
    the crawler hands it to Chromium, and Chromium waits out the full timeout on a
    response that was a PDF all along. On that one site it cost twelve PDFs - the
    fee structure and the AICTE approval among them - and several minutes of
    browser timeouts.

    So the query string counts too: any parameter VALUE ending in a document
    extension means a document. Deliberately the value, not the parameter name -
    `?id=`, `?file=`, `?f=`, `?download=` and `?doc=` are all in use, and the
    filename is the one part that is consistent.
    """
    parts = urlsplit(url)
    if _extension_of(url) in DOCUMENT_EXTENSIONS:
        return True
    for _key, value in parse_qsl(parts.query, keep_blank_values=True):
        candidate = value.strip().lower()
        # Strip anything after the extension: `?id=fees.pdf&v=2` arrives as one
        # value only when the site does not encode the ampersand, but
        # `?file=/docs/fees.pdf#page=3` does happen.
        for extension in DOCUMENT_EXTENSIONS:
            if candidate.endswith(extension) or f"{extension}?" in candidate:
                return True
    return False


def document_content_type(content_type: str | None, disposition: str | None) -> bool:
    """True when the RESPONSE says file, even though the URL said page.

    Needed for viewers that carry no filename at all (`download.php?id=4821`):
    the only evidence is Content-Type, or a Content-Disposition naming a .pdf.
    """
    if content_type and content_type.split(";", 1)[0].strip().lower() in DOCUMENT_CONTENT_TYPES:
        return True
    if disposition and "attachment" in disposition.lower():
        lowered = disposition.lower()
        if any(f"{extension}" in lowered for extension in DOCUMENT_EXTENSIONS):
            return True
    return False


# Path fragments that are never useful reference material and are often infinite
# or personalised.
_SKIP_PATH_PATTERNS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern)
    for pattern in (
        r"/wp-admin(/|$)",
        r"/wp-login",
        r"/wp-json(/|$)",
        r"/xmlrpc\.php",
        r"/login(/|$)",
        r"/signin(/|$)",
        r"/sign-in(/|$)",
        r"/logout(/|$)",
        r"/register(/|$)",
        r"/signup(/|$)",
        r"/sign-up(/|$)",
        r"/cart(/|$)",
        r"/checkout(/|$)",
        r"/basket(/|$)",
        r"/account(/|$)",
        r"/my-account(/|$)",
        r"/profile(/|$)",
        r"/dashboard(/|$)",
        r"/admin(/|$)",
        r"/feed(/|$)",
        r"/rss(/|$)",
        r"/comments/feed",
        r"/tag/",
        r"/tags/",
        r"/author/",
        r"/search(/|$)",
        r"/\?replytocom=",
        r"/print(/|$)",
        r"/embed(/|$)",
        r"/privacy-policy",
        r"/terms",
        r"/cookie",
    )
)

# A date-like path is a calendar: effectively unbounded.
_CALENDAR_RE: Final = re.compile(r"/(19|20)\d{2}(/\d{1,2}){1,2}(/|$)")
# ?date=2027-03 style calendar navigation.
_CALENDAR_QUERY_RE: Final = re.compile(r"(^|&)(date|month|year|day|cal|calendar)=", re.IGNORECASE)

# A path segment repeated this many times is a relative-link loop
# (/a/b/a/b/a/b/...).
_REPEAT_LIMIT: Final[int] = 3
# How many distinct query-string variants of one path we will crawl.
_MAX_QUERY_VARIANTS_PER_PATH: Final[int] = 50


def registrable_domain(url_or_host: str) -> str:
    """example.com for www.example.com, blog.example.com and example.com alike."""
    host = url_or_host
    if "://" in url_or_host:
        host = urlsplit(url_or_host).hostname or ""
    parts = _extract(host)
    if not parts.domain:
        return host.lower()
    return (
        f"{parts.domain}.{parts.suffix}".strip(".").lower()
        if parts.suffix
        else parts.domain.lower()
    )


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def normalize_url(url: str, base: str | None = None) -> str:
    """Canonical form of `url`, resolved against `base` if it is relative.

    Lowercases the scheme and host, drops the fragment and any default port,
    removes tracking parameters, sorts the remaining query, and collapses `..`.
    A trailing slash on a directory-looking path is kept as-is: some sites serve
    different content for `/a` and `/a/`, so rewriting it would be a guess.
    """
    if base:
        url = urljoin(base, url)

    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower().rstrip(".")

    netloc = host
    if parts.port and parts.port not in (80, 443):
        netloc = f"{host}:{parts.port}"

    path = posixpath.normpath(parts.path or "/")
    if path == ".":
        path = "/"
    # normpath strips a meaningful trailing slash; put it back.
    if (parts.path or "/").endswith("/") and not path.endswith("/"):
        path += "/"

    query_pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in _TRACKING_PARAMS and not key.lower().startswith(_TRACKING_PREFIXES)
    ]
    query = urlencode(sorted(query_pairs))

    return urlunsplit((scheme, netloc, path, query, ""))


@dataclass
class CrawlScope:
    """What counts as "this site", and which URLs inside it are worth fetching."""

    start_url: str
    include_subdomains: bool = False
    include_patterns: list[str] = field(default_factory=list)
    exclude_patterns: list[str] = field(default_factory=list)
    # Per-path count of query variants already accepted, for trap detection.
    _query_variants: defaultdict[str, set[str]] = field(
        default_factory=lambda: defaultdict(set), repr=False
    )

    def __post_init__(self) -> None:
        self.start_url = normalize_url(self.start_url)
        self.domain = registrable_domain(self.start_url)
        self.start_host = host_of(self.start_url)

    # --- scope ---------------------------------------------------------

    def is_same_site(self, url: str) -> bool:
        """Same registrable domain, and - unless subdomains are included - the same
        host modulo a `www.` prefix.

        www.example.com and example.com are one site: treating them as two would
        double every page of most websites.
        """
        if registrable_domain(url) != self.domain:
            return False
        if self.include_subdomains:
            return True
        host = host_of(url)
        return host.removeprefix("www.") == self.start_host.removeprefix("www.")

    # --- filtering -------------------------------------------------------

    def is_document_link(self, url: str) -> bool:
        return looks_like_document_url(url)

    def filter_reason(self, url: str) -> str | None:
        """Why this URL should not be fetched as a page, or None if it should.

        The reason string is stored on the crawl page and shown to the customer,
        so it is machine-readable here and translated for display in the UI.
        """
        parts = urlsplit(url)
        path = parts.path or "/"

        extension = _extension_of(url)
        if extension in _BINARY_EXTENSIONS:
            return "filtered"
        if looks_like_document_url(url):
            # Not a page; handled as a linked document instead. Checked through
            # looks_like_document_url so a sitemap entry for view.php?id=x.pdf is
            # recognised here too, not only at link-extraction time.
            return "is_document"

        lowered = path.lower()
        for pattern in _SKIP_PATH_PATTERNS:
            if pattern.search(lowered):
                return "filtered"

        if _CALENDAR_RE.search(lowered) or _CALENDAR_QUERY_RE.search(parts.query or ""):
            return "crawl_trap"

        if _has_repeated_segment(lowered):
            return "crawl_trap"

        # Customer rules last, so an explicit include cannot resurrect a trap.
        if self.exclude_patterns and _matches_any(url, path, self.exclude_patterns):
            return "excluded_by_pattern"
        if self.include_patterns and not _matches_any(url, path, self.include_patterns):
            return "not_included_by_pattern"

        return None

    def note_query_variant(self, url: str) -> str | None:
        """Records a query variant, returning "crawl_trap" past the per-path limit.

        Separate from filter_reason because it MUTATES: faceted search produces
        thousands of `?colour=red&size=9` variants of one path, and the only way to
        see that is to count them as they arrive.
        """
        parts = urlsplit(url)
        if not parts.query:
            return None
        key = f"{parts.netloc}{parts.path}"
        variants = self._query_variants[key]
        if parts.query in variants:
            return None
        if len(variants) >= _MAX_QUERY_VARIANTS_PER_PATH:
            return "crawl_trap"
        variants.add(parts.query)
        return None


def _extension_of(url: str) -> str:
    path = urlsplit(url).path or ""
    _, _, last = path.rpartition("/")
    if "." not in last:
        return ""
    return last[last.rfind(".") :].lower()


def _has_repeated_segment(path: str) -> bool:
    segments = [segment for segment in path.split("/") if segment]
    counts: dict[str, int] = {}
    for segment in segments:
        counts[segment] = counts.get(segment, 0) + 1
        if counts[segment] >= _REPEAT_LIMIT:
            return True
    return False


def _matches_any(url: str, path: str, patterns: list[str]) -> bool:
    """Glob matching against both the path and the full URL.

    Both, because a customer writing `/courses/*` means the path while one writing
    `*example.com/courses*` means the URL, and guessing wrong silently excludes
    their whole site.
    """
    from fnmatch import fnmatch

    return any(fnmatch(path, pattern) or fnmatch(url, pattern) for pattern in patterns)
