"""Redaction of personal data before any text leaves for a tracing backend.

Langfuse is a third-party service. Everything this project sends there is subject
to someone else's retention policy and someone else's access control, so the one
category that must never arrive is the personal data a prospective student typed
into a chat box - or that a crawler lifted off a "Contact us" page.

The patterns are deliberately Indian-specific, because the product is: a generic
PII matcher would miss a bare ten-digit mobile number written without a country
code, which is how Indian phone numbers are almost always written.

OVER-REDACTION IS THE INTENDED BIAS. A twelve-digit row id that looks like an
Aadhaar number gets masked, and that is the right trade: a trace with one number
replaced by a label is still useful for debugging, and a trace containing a real
Aadhaar number is a reportable incident. The one thing the patterns are careful
NOT to eat is the four-to-six digit range that fees, years and page numbers live
in, since those are the facts the traces exist to explain.

Applied to every captured field regardless of the capture flag: the flag decides
WHETHER text is captured, and this decides what that text may contain. Relying on
the flag alone would mean one misconfiguration is the difference between a clean
trace and a leak.
"""

from __future__ import annotations

import re
from typing import Any

# name -> (pattern, replacement). Order matters: email runs before phone so that
# the digits inside an address are not mistaken for a mobile number.
_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    # PAN: five letters, four digits, one letter. Anchored on word boundaries so
    # it cannot fire mid-token inside a hash or an id.
    (
        "pan",
        re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
        "[PAN]",
    ),
    # Aadhaar: twelve digits, optionally grouped 4-4-4 by spaces or hyphens.
    # Checked BEFORE phone, because a 12-digit run would otherwise have its first
    # ten digits taken for a mobile number.
    #
    # The lookbehind is load-bearing: "+919876543210" is a mobile number with a
    # country code, and without it the twelve digits "919876543210" match here
    # first and the number is labelled an Aadhaar. A bare twelve-digit run with no
    # "+" stays ambiguous and is still masked as an Aadhaar, which is the safe
    # direction to be wrong in.
    (
        "aadhaar",
        re.compile(r"(?<![+\d])\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b"),
        "[AADHAAR]",
    ),
    # Indian mobile: optional +91/0091/91 prefix, then a 10-digit number starting
    # 6-9. The leading-digit rule is what keeps five-digit fees and four-digit
    # years out of it.
    (
        "phone",
        re.compile(r"(?<![0-9])(?:(?:\+?91|0091)[ -]?)?[6-9][0-9]{4}[ -]?[0-9]{5}(?![0-9])"),
        "[PHONE]",
    ),
)

# A trace field should never carry a whole document. Truncation is part of
# masking because an oversized payload is its own kind of leak: it is how an
# entire uploaded prospectus ends up in a third-party system.
MAX_FIELD_CHARS = 10_000


def mask_text(value: str) -> str:
    """Replaces personal data in one string."""
    masked = value
    for _, pattern, replacement in _PATTERNS:
        masked = pattern.sub(replacement, masked)
    if len(masked) > MAX_FIELD_CHARS:
        masked = masked[:MAX_FIELD_CHARS] + "…[truncated]"
    return masked


def mask(value: Any) -> Any:
    """Masks a whole payload, recursing through dicts, lists and tuples.

    Keys are left alone: they are our own field names, not user content, and
    masking them would make traces unreadable.
    """
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, dict):
        return {key: mask(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [mask(item) for item in value]
    return value


def found_patterns(value: str) -> set[str]:
    """Which categories match. For tests and for a redaction self-check."""
    return {name for name, pattern, _ in _PATTERNS if pattern.search(value)}
