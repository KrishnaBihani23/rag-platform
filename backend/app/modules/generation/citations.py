"""Citation validation: the last line of defence against a confident invention.

The prompt asks for [n] after every fact. Models mostly comply, and the failures
are specific and worth handling rather than hoping about:

1. A marker pointing at a source that does not exist ([7] when four were given).
   The model is pattern-matching the format, not reading. The marker is removed:
   a wrong pointer is worse than none, because it looks checkable and is not.

2. Markers that are valid but not contiguous ([2] and [4] of four sources). Fine
   for the model, confusing for a reader looking at two citation cards numbered 2
   and 4. They are renumbered 1..k in order of first use.

3. A factual-looking answer with NO valid citations. This is the dangerous one:
   it is exactly what a hallucination looks like. The answer is replaced wholesale
   with the configured fallback and the status becomes no_info. Losing a correct
   but uncited answer is an acceptable price - the alternative is telling a parent
   a fee we made up.

The fallback itself is deliberately exempt from (3): it states no facts, so having
no citations is correct rather than suspicious.

4. A greeting in front of the answer ("Hello! The fee is 68,000 rupees [1]").
   answer_v2 tells the model not to, and it mostly obeys, but "mostly" is not a
   property worth shipping on every answer a parent reads. The leading greeting
   is removed here, deterministically, and counted - see strip_greeting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.modules.retrieval.hybrid import Candidate

# [1] or [1, 2] or [1][2] - models produce all three.
_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# A greeting only counts when it OPENS the answer and is followed by punctuation
# or the end of the clause: "Hello! The fee is..." is filler, "Hi there, I can
# help" would be too, but "We say hello to every new batch" is the answer itself
# and must survive. The optional trailing address ("Hello sir", "Hi there") is
# matched because models add it; the comma form needs the punctuation so that
# "Hello world" is not mistaken for a greeting plus content.
_LEADING_GREETING_RE = re.compile(
    r"""^\s*
    (?:hello|hi+|hey+|namaste|namaskar|namastey|greetings)   # the greeting word
    (?:\s+(?:there|sir|madam|ji))?                            # an optional address
    \s*[!,.…]+\s*                                            # punctuation, required
    """,
    re.IGNORECASE | re.VERBOSE,
)

# The same words, when the USER opens with one. Someone who says "hi, what are
# the fees?" is owed a greeting back, and stripping it would be rude.
_USER_GREETED_RE = re.compile(
    r"^\s*(?:hello|hi+|hey+|namaste|namaskar|namastey|good\s+(?:morning|afternoon|evening))\b",
    re.IGNORECASE,
)


def user_greeted(message: str) -> bool:
    """Whether the user's own message opens with a greeting."""
    return bool(_USER_GREETED_RE.match(message or ""))


def strip_greeting(text: str) -> tuple[str, bool]:
    """Removes a greeting that opens `text`. Returns the text and whether it changed.

    Only ONE leading greeting is removed: "Hello! Hi! The fee..." is a different
    kind of broken and stripping repeatedly would risk eating real content.
    """
    stripped = _LEADING_GREETING_RE.sub("", text, count=1)
    if stripped == text:
        return text, False
    # Removing "Hello! " can leave the next word lowercase only if the model
    # wrote it that way; it is left alone, because capitalising it would be
    # guessing at a sentence boundary we did not create.
    cleaned = stripped.lstrip()
    if not cleaned:
        # The whole answer was a greeting. Nothing to strip to.
        return text, False
    return cleaned, True


SNIPPET_CHARS = 200
# What the widget may show behind "Show more". A visitor verifying a fee or a
# date needs the sentence around the number, and a 200-character snippet cuts
# through exactly that - the number was visible and the year was not. Capped
# rather than unbounded because this is sent to an untrusted page on someone
# else's website, and a chunk is at most a page of text we have no reason to
# publish in full there.
EXPANDED_CHARS = 1000

FALLBACK_ANSWER = (
    "I don't have that information. You can contact the institute directly for details."
)


@dataclass
class Citation:
    n: int
    document_id: str | None
    title: str | None
    url: str | None
    filename: str | None
    page_start: int | None
    heading_path: str | None
    snippet: str
    # The cited chunk, up to EXPANDED_CHARS. Carried with the citation so "Show
    # more" in the widget costs no extra request: the visitor is on someone
    # else's page and a second round trip there is a second chance to fail.
    expanded: str = ""
    chunk_id: str | None = None


@dataclass
class ValidatedAnswer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    answer_status: str = "answered"
    status_reason: str | None = None
    # chunk_ids the model actually cited, for message_sources.cited.
    cited_chunk_ids: list[str] = field(default_factory=list)
    changed: bool = False
    # How many markers pointed at a source that did not exist. The number a
    # model invents is the clearest signal that it is not reading the context,
    # so it is counted rather than merely corrected.
    markers_removed: int = 0
    # Whether a leading greeting was removed. Counted so the prompt's compliance
    # is measurable rather than assumed: if this is true on most answers, the
    # prompt needs work and the safety net is hiding it.
    greeting_stripped: bool = False


def _is_fallback(text: str) -> bool:
    """True when the answer IS the configured no-information reply.

    Compared loosely (case and punctuation insensitive) because models add a
    trailing full stop or capitalise differently, and a near-miss here would flag
    a correct refusal as a hallucination.
    """
    normalised = re.sub(r"[^a-z ]", "", text.lower()).strip()
    expected = re.sub(r"[^a-z ]", "", FALLBACK_ANSWER.lower()).strip()
    return normalised.startswith(expected[:40])


def _looks_factual(text: str) -> bool:
    """Whether an answer asserts anything worth citing.

    A short acknowledgement or a question back to the user is not a factual claim
    and should not be replaced by the fallback for lacking a citation.
    """
    words = text.split()
    if len(words) < 6:
        return False
    return not _is_fallback(text)


def validate_citations(
    answer: str,
    context_candidates: list[Candidate],
    *,
    fallback: str | None = None,
    user_message: str | None = None,
) -> ValidatedAnswer:
    """Removes invalid markers, renumbers the rest, and guards against no citations.

    `user_message` is needed only to decide whether a greeting is appropriate: it
    is not inspected for anything else.
    """
    fallback_text = fallback or FALLBACK_ANSWER
    original = answer.strip()
    greeting_stripped = False
    if not user_greeted(user_message or ""):
        original, greeting_stripped = strip_greeting(original)
    valid_count = len(context_candidates)

    # First pass: find which sources are genuinely referenced, in order of use.
    order: list[int] = []
    for match in _MARKER_RE.finditer(original):
        for part in match.group(1).split(","):
            try:
                number = int(part.strip())
            except ValueError:
                continue
            if 1 <= number <= valid_count and number not in order:
                order.append(number)

    renumbering = {old: new for new, old in enumerate(order, start=1)}

    removed = 0

    def _rewrite(match: re.Match[str]) -> str:
        nonlocal removed
        kept = []
        for part in match.group(1).split(","):
            try:
                number = int(part.strip())
            except ValueError:
                continue
            if number in renumbering:
                kept.append(renumbering[number])
            else:
                removed += 1
        if not kept:
            # Every number in this marker pointed at a source that does not
            # exist, so the marker goes entirely.
            return ""
        return "".join(f"[{n}]" for n in sorted(set(kept)))

    text = _MARKER_RE.sub(_rewrite, original)
    # Removing a marker can leave " ." or a double space behind.
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    if not order and _looks_factual(text):
        return ValidatedAnswer(
            text=fallback_text,
            citations=[],
            answer_status="no_info",
            status_reason="uncited_answer",
            changed=True,
            markers_removed=removed,
            greeting_stripped=greeting_stripped,
        )

    citations = []
    cited_chunk_ids = []
    for old_number in order:
        candidate = context_candidates[old_number - 1]
        snippet = candidate.text[:SNIPPET_CHARS]
        if len(candidate.text) > SNIPPET_CHARS:
            snippet += "..."
        citations.append(
            Citation(
                n=renumbering[old_number],
                document_id=str(candidate.document_id) if candidate.document_id else None,
                title=candidate.title,
                url=candidate.url,
                filename=candidate.filename,
                page_start=candidate.page_start,
                heading_path=candidate.heading_path,
                snippet=snippet,
                expanded=candidate.text[:EXPANDED_CHARS],
                chunk_id=str(candidate.chunk_id) if candidate.chunk_id else None,
            )
        )
        cited_chunk_ids.append(str(candidate.chunk_id))

    status = "no_info" if _is_fallback(text) else "answered"
    return ValidatedAnswer(
        text=text,
        citations=citations,
        answer_status=status,
        status_reason=None,
        cited_chunk_ids=cited_chunk_ids,
        changed=text != original or greeting_stripped,
        markers_removed=removed,
        greeting_stripped=greeting_stripped,
    )
