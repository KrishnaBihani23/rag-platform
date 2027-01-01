"""Rewriting a student's question into the words the institute's own pages use.

The problem, observed on a real college site: "where is the college" scored 0.356
best dense similarity against a 0.40 gate and was refused, while the FAQ chunk
"PICT is located at the South part of Pune City..." sat at rank 5 of the same
retrieval. The question and the answer were about the same thing and shared almost
no vocabulary, because a website never calls itself "the college" - it calls
itself PICT.

So before retrieval - and ONLY before retrieval - generic self-references are
replaced with the institute's name and its main alias. "where is the college"
becomes "where is PICT Pune Institute of Computer Technology", which embeds close
to the chunk that answers it and also gives the keyword arm a specific term to
AND on.

WHAT THIS DELIBERATELY DOES NOT TOUCH. The user's original text is what goes to
the model, always. Rewriting the prompt would change the question the student
asked - an answer that silently swaps their words for ours reads as a non-sequitur
when the substitution is wrong, and there is no way for them to correct it. The
rewrite is a retrieval device, so it lives entirely inside retrieval.

The name is the institute's own, taken from the bot configuration, defaulted from
the tenant name at signup and editable in Settings. Aliases exist because
institutes have two names - the acronym everyone uses and the full legal name on
the approval letter - and chunks use them interchangeably.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

# Generic self-references, longest first so "this college" is matched before
# "college" would be. Each is a phrase, never a bare word: replacing every
# occurrence of "college" would turn "is there a college bus" into
# "is there a PICT bus", and more importantly would rewrite questions about OTHER
# colleges into questions about this one.
_ENGLISH_PHRASES: Final[tuple[str, ...]] = (
    "this institution",
    "your institution",
    "the institution",
    "this university",
    "your university",
    "the university",
    "this institute",
    "your institute",
    "the institute",
    "this college",
    "your college",
    "the college",
    "this school",
    "your school",
    "the school",
    "this academy",
    "the academy",
    "this campus",
    "your campus",
    "the campus",
    "your place",
)

# Hinglish and Marathi forms, as students actually type them. Romanised without
# diacritics because that is how they arrive from a phone keyboard.
_HINGLISH_PHRASES: Final[tuple[str, ...]] = (
    "aapke college",
    "aapka college",
    "aapki college",
    "apke college",
    "apka college",
    "tumhara college",
    "tumhare college",
    "tumhara institute",
    "aapka institute",
    "aapke institute",
    "aapka campus",
    "aapke campus",
    "is college",
    "is institute",
    "yaha college",
    "yahan college",
    "hamara college",
    "aaplya mahavidyalaya",
    "tumcha college",
    "tumche college",
)

# "college kaha hai" / "institute kahan hai" - the noun is generic and the
# question word follows it, so the phrase list above does not catch it.
_BARE_NOUN_QUESTIONS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(college|institute|campus|university|school)\s+(kaha|kahan|kuthe|where|address)\b",
        r"\b(college|institute|campus)\s+(ka|ki|ke)\s+(address|patta|location)\b",
    )
)

_PHRASES: Final[tuple[str, ...]] = tuple(
    sorted(_ENGLISH_PHRASES + _HINGLISH_PHRASES, key=len, reverse=True)
)


@dataclass(frozen=True)
class RewrittenQuery:
    """The retrieval query, and whether it differs from what was asked."""

    text: str
    substituted: bool
    institute_name: str | None = None


def institute_identity(config: dict[str, object] | None) -> tuple[str | None, list[str]]:
    """(name, aliases) from a bot's configuration, ignoring malformed values."""
    if not config:
        return None, []
    raw_name = config.get("institute_name")
    name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None
    raw_aliases = config.get("institute_aliases")
    aliases: list[str] = []
    if isinstance(raw_aliases, list):
        aliases = [str(item).strip() for item in raw_aliases if str(item).strip()]
    return name, aliases


def rewrite_for_retrieval(
    query: str,
    *,
    institute_name: str | None,
    aliases: list[str] | None = None,
) -> RewrittenQuery:
    """Replaces generic self-references in `query` with the institute's name.

    The replacement is the name plus its FIRST alias, not all of them: an
    institute with five aliases would otherwise produce a query that is mostly
    names, and the extra tokens dilute the embedding of whatever was actually
    being asked. The first alias is the full legal name in practice, which is what
    formal pages - approval letters, the mandatory disclosure - use.
    """
    if not institute_name or not query.strip():
        return RewrittenQuery(text=query, substituted=False, institute_name=institute_name)

    alias_list = aliases or []
    replacement = institute_name
    if alias_list:
        replacement = f"{institute_name} {alias_list[0]}"

    rewritten = query
    substituted = False

    for phrase in _PHRASES:
        pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
        if pattern.search(rewritten):
            rewritten = pattern.sub(replacement, rewritten)
            substituted = True

    if not substituted:
        for pattern in _BARE_NOUN_QUESTIONS:
            match = pattern.search(rewritten)
            if match:
                # Only the generic noun is replaced; the question word that
                # follows it is what makes the question a question.
                rewritten = rewritten[: match.start(1)] + replacement + rewritten[match.end(1) :]
                substituted = True
                break

    # A question that never names the institute at all still benefits from it
    # being present - "what is the fee" retrieves a generic fee page on any site -
    # but adding the name to EVERY query was measurably worse: it pulled the
    # "About <name>" page into every retrieval. So nothing is added unless the
    # student used a generic self-reference.
    return RewrittenQuery(
        text=" ".join(rewritten.split()),
        substituted=substituted,
        institute_name=institute_name,
    )
