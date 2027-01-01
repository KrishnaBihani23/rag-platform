"""Which page to fetch next when the page budget is smaller than the site.

A college site has a few hundred pages and the owner asks for fifty. Plain
breadth-first then spends the fifty on whatever the home page happens to link
first, which on a WordPress theme is the photo gallery, the news archive and the
"Chairman's Message". The fee structure sits two clicks away behind
/admissions/ and never gets fetched - and the bot then refuses the single most
common question an institute is asked.

So the frontier is ordered by how likely a URL is to answer a student's question,
and depth only breaks ties. The signal is the URL path plus the anchor text that
pointed at it: both are written by the site's own authors for humans, which makes
them a better guide than anything we could infer from the HTML we have not
fetched yet.

The vocabulary is deliberately Indian-institute-shaped: "intake", "cutoff",
"prospectus" and "EOA" mean nothing on a generic site and everything here, and the
Hinglish/Devanagari forms appear on bilingual college sites (`/pravesh`,
`/shulk`, `/mahavidyalaya`).
"""

from __future__ import annotations

import re
from typing import Final
from urllib.parse import urlsplit

# Lower sorts first: this is a min-heap priority, not a score.
PRIORITY_CRITICAL: Final[int] = 0
PRIORITY_HIGH: Final[int] = 1
PRIORITY_NORMAL: Final[int] = 2
PRIORITY_LOW: Final[int] = 3

# The questions an institute is actually asked, in the words its own site uses.
_CRITICAL_TERMS: Final[tuple[str, ...]] = (
    "admission",
    "admissions",
    "fee",
    "fees",
    "feestructure",
    "fee-structure",
    "eligibility",
    "intake",
    "cutoff",
    "cut-off",
    "prospectus",
    "brochure",
    "contact",
    "contact-us",
    # Hinglish / Marathi / Hindi forms seen on bilingual institute sites.
    "pravesh",
    "shulk",
    "shulkh",
    "sampark",
    "प्रवेश",
    "शुल्क",
    "संपर्क",
)

_HIGH_TERMS: Final[tuple[str, ...]] = (
    "course",
    "courses",
    "program",
    "programme",
    "programs",
    "programmes",
    "department",
    "departments",
    "placement",
    "placements",
    "about",
    "about-us",
    "faq",
    "faqs",
    "hostel",
    "hostels",
    "scholarship",
    "scholarships",
    "syllabus",
    "curriculum",
    "academics",
    "academic",
    "apply",
    "how-to-apply",
    "principal",
    "director",
    "campus",
    "facilities",
    "approval",
    "affiliation",
    "mandatory-disclosure",
    "abhyaskram",
    "vibhag",
    "chhatravas",
    "mahavidyalaya",
    "विभाग",
    "अभ्यासक्रम",
)

# Pages that are real content but almost never the answer to a question. Fetched
# only once the useful ones are exhausted.
_LOW_TERMS: Final[tuple[str, ...]] = (
    "gallery",
    "photo",
    "photos",
    "image",
    "images",
    "news",
    "event",
    "events",
    "notice",
    "notices",
    "circular",
    "circulars",
    "archive",
    "archives",
    "blog",
    "media",
    "press",
    "alumni",
    "gallery-2",
    "sitemap",
    "testimonial",
    "testimonials",
)

_WORD_RE: Final = re.compile(r"[a-z0-9\u0900-\u097f]+")


def _tokens(text: str) -> set[str]:
    """Words in a path or anchor, hyphen- and underscore-separated forms included.

    `/fee-structure-2026` has to yield `fee` and `fee-structure`, so both the
    split words and the whole segments go in.
    """
    lowered = text.lower()
    tokens = set(_WORD_RE.findall(lowered))
    for segment in re.split(r"[/_\s]+", lowered):
        segment = segment.strip(".")
        if segment:
            tokens.add(segment)
    return tokens


def url_priority(url: str, anchor_text: str = "") -> int:
    """How eagerly to fetch `url`, from PRIORITY_CRITICAL to PRIORITY_LOW.

    The start URL of a crawl is handled by the caller, not here: a home page
    rarely contains any of these words and is always worth fetching first.
    """
    parts = urlsplit(url)
    haystack = _tokens(f"{parts.path} {parts.query} {anchor_text}")

    if haystack & set(_CRITICAL_TERMS):
        return PRIORITY_CRITICAL
    if haystack & set(_HIGH_TERMS):
        return PRIORITY_HIGH
    if haystack & set(_LOW_TERMS):
        return PRIORITY_LOW
    return PRIORITY_NORMAL
