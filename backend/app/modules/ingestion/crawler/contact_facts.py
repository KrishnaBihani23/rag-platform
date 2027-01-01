"""Telling a footer that is noise from a footer that is the answer.

Site-wide boilerplate removal is necessary: a block that appears on forty pages
produces forty near-identical chunks, every one of which matches every query.
But the block an Indian institute repeats on every page is its FOOTER, and the
footer is where the address, the phone number, the admissions email and the
office timings live. Removing it removes the answer to "where is the college",
"what are the contact details" and "when is the office open" - three of the
commonest questions a chatbot is asked - while leaving the photo gallery intact.

So a candidate boilerplate block is examined before it is dropped. If it carries
a fact a student would ask for, it is kept once, in a synthetic per-source
document, and removed from the forty pages. Indexed exactly once: searchable,
citable, and not crowding anything out.

The signals are deliberately Indian-shaped. `+91 20 2437 1101` and
`020-24371101` are both phone numbers here and neither matches a generic
international pattern; a six-digit PIN code is the single most reliable marker
of an Indian address; and "Dhankawadi, Pune 411043" has no street number at all,
so a street-number heuristic would miss it entirely.
"""

from __future__ import annotations

import re
from typing import Final

# +91 98765 43210, 020-24371101, (020) 2437 1101, 98765-43210.
_PHONE_RE: Final = re.compile(
    r"(?:\+?91[\s\-.]?)?(?:\(?0?\d{2,4}\)?[\s\-.]?)?\d{3}[\s\-.]?\d{3,4}(?!\d)"
)
_EMAIL_RE: Final = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# An Indian PIN code: six digits, not part of a longer run, first digit 1-8.
_PIN_RE: Final = re.compile(r"(?<!\d)[1-8]\d{5}(?!\d)")
# 9:00 am to 5:30 pm, 10 AM - 6 PM, 9.00 to 17.00 hrs.
_TIMING_RE: Final = re.compile(
    r"\b\d{1,2}[:.]?\d{0,2}\s*(?:a\.?m\.?|p\.?m\.?|hrs?)\b|\b\d{1,2}\s*(?:am|pm)\b",
    re.IGNORECASE,
)

_CONTACT_WORDS: Final[frozenset[str]] = frozenset(
    {
        "address",
        "contact",
        "phone",
        "telephone",
        "tel",
        "mobile",
        "email",
        "e-mail",
        "location",
        "campus",
        "office",
        "timing",
        "timings",
        "hours",
        "reach",
        "located",
        "situated",
        "pin",
        "pincode",
        "fax",
        "helpline",
        "enquiry",
        "enquiries",
        "inquiry",
        # Marathi / Hindi forms on bilingual sites.
        "patta",
        "sampark",
        "karyalay",
    }
)

# A block has to be short enough to be a footer. A 400-word page that merely
# mentions "contact" is not boilerplate worth preserving; it is a contact page,
# and it is indexed as itself.
MAX_FACT_BLOCK_WORDS: Final[int] = 120


def contact_signals(text: str) -> list[str]:
    """Which contact-ish facts `text` carries, in the order they were looked for.

    Returned as a list rather than a bool so the reason a footer was kept can be
    logged and shown: "kept because it contains a phone number and a PIN code"
    is reviewable, "kept" is not.
    """
    signals: list[str] = []
    lowered = text.lower()

    if _EMAIL_RE.search(text):
        signals.append("email")
    if _PIN_RE.search(text):
        signals.append("pin_code")
    # The phone pattern is loose enough to match a long number that is not a phone
    # number (a fee amount, a year range). Requiring a contact word or an explicit
    # +91/0-prefix nearby is what keeps "Rs. 1,25,000 per year" out.
    looks_dialable = (
        "+91" in text or re.search(r"\b0\d{2,4}[\s\-]", text) or _has_contact_word(lowered)
    )
    if _PHONE_RE.search(text) and looks_dialable:
        signals.append("phone")
    if _TIMING_RE.search(text) and _has_contact_word(lowered):
        signals.append("timings")
    if _has_contact_word(lowered) and not signals:
        # A word alone is weak evidence, so it only counts when nothing stronger
        # was found AND the block is short - "Contact us" as a footer heading is
        # worth keeping next to the block that follows it.
        signals.append("contact_word")

    return signals


def _has_contact_word(lowered: str) -> bool:
    return bool(_CONTACT_WORDS & set(re.findall(r"[a-z]+", lowered)))


def is_worth_keeping(text: str) -> bool:
    """Whether this boilerplate block should survive as a site-wide fact."""
    if len(text.split()) > MAX_FACT_BLOCK_WORDS:
        return False
    signals = contact_signals(text)
    if not signals:
        return False
    # A bare contact word with no number, address or email behind it is a
    # navigation link ("Contact"), not a fact.
    return signals != ["contact_word"]


def extract_contact_lines(html: str) -> list[str]:
    """Contact-ish lines from a page's RAW HTML, before the extractor sees it.

    This reads the raw markup rather than the extracted blocks, and that is the
    whole point. The article extractor removes `<footer>` and everything outside
    `<main>` by design - correctly, for an article - so on a real college site the
    address does not survive to be classified as boilerplate at all. It is simply
    never extracted, and "where is the college" then has no chunk to match
    however good the gate is.

    So the footer is harvested separately, per page. The caller counts the lines
    across pages and keeps the repeated ones ONCE, in the site-wide information
    document; a line that appears on one page only is part of that page and is
    left alone.

    Deliberately narrow about where it looks: `<footer>`, `<address>`, and
    elements whose class or id names contact. Scanning the whole document would
    pull in the fee table (it has numbers) and every navigation label.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    candidates: list[str] = []

    containers = list(soup.find_all(["footer", "address"]))
    for attribute in ("class", "id"):
        for element in soup.find_all(attrs={attribute: True}):
            value = element.get(attribute)
            text = " ".join(value) if isinstance(value, list) else str(value)
            if any(word in text.lower() for word in ("footer", "contact", "address", "sampark")):
                containers.append(element)

    for container in containers:
        for line in container.get_text("\n", strip=True).split("\n"):
            cleaned = " ".join(line.split())
            if cleaned and cleaned not in candidates and is_worth_keeping(cleaned):
                candidates.append(cleaned)

    # A page with no <footer> at all: the markup is a plain <p> after </main>,
    # which is what many WordPress themes produce. Fall back to scanning the
    # short paragraphs of the document, still filtered by is_worth_keeping.
    if not candidates:
        for element in soup.find_all(["p", "div", "span", "li"]):
            if element.find(["p", "div", "li"]):
                # Only leaf-ish elements, or the whole body matches once.
                continue
            cleaned = " ".join(element.get_text(" ", strip=True).split())
            if cleaned and cleaned not in candidates and is_worth_keeping(cleaned):
                candidates.append(cleaned)

    return candidates
