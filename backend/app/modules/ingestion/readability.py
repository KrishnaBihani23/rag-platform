"""Does this text read as language, or did the extractor produce rubbish?

Written for one observed failure. `AII_EOA_Approval_2026.pdf` - an AICTE approval
table on a real college site - came out of pdfplumber with its rotated column
headers in reverse character order: `emiT traP/lluF` for "Full/Part Time",
`devorppA ekatnI` for "Intake Approved", `noitaroballoC ngieroF` for "Foreign
Collaboration". Two of the five context slots in one answer were that text. It is
not a rare case: any PDF generator that writes rotated table headers as
individually-placed glyphs can produce it, and a table header is exactly the part
that tells you what the numbers underneath MEAN.

The test is a readability score: the share of a string's alphabetic tokens that
are real English words. Reversing a string is close to a free operation and an
English word reversed is almost never another English word, so comparing the two
scores is a reliable, deterministic test with no model and no network.

WHAT IS DELIBERATELY NOT FLAGGED. A readability score is a test for English, and
plenty of perfectly good content is not English:

  * Devanagari - a Marathi or Hindi page scores 0.0 and is completely fine.
  * A fee table - "2024-25 | 1,25,000 | 85,000 | 12" has no alphabetic tokens at
    all, and is one of the most valuable chunks on an institute's site.
  * Codes and abbreviations - "CSE", "AICTE", "B.E.", "EOA" are not dictionary
    words and never will be.

So every threshold here is applied only to text that has enough ordinary
alphabetic tokens for the question to mean anything, and the exemptions are
checked first. The cost of a false positive is hiding a real answer; the cost of
a false negative is one garbled chunk among hundreds. They are not symmetric.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Final

_WORDLIST_PATH: Final = Path(__file__).with_name("data") / "english_50k.txt"

# Tokens shorter than this are not evidence either way: "of", "is", "to" are
# English, and so are "fo", "si" and "ot" when reversed. Three letters is where
# reversal starts being informative.
MIN_TOKEN_LENGTH: Final[int] = 3

# Below this many scoreable tokens, a LOW score is noise. A two-word heading is
# not worth condemning a chunk over.
MIN_TOKENS_FOR_VERDICT: Final[int] = 4

# Reversal needs far less evidence than condemnation, and this is the whole
# reason the two thresholds are separate. A rotated table header is two or three
# words - "Intake Approved", "Full/Part Time" - so a four-token minimum would
# have excluded every case this exists for. Two tokens is enough because the
# comparison is between a string and its own reverse rather than against an
# absolute standard: "devorppa ekatni" scoring 0.0 against "approved intake"
# scoring 1.0 is not a close call at any length.
MIN_TOKENS_FOR_REVERSAL: Final[int] = 2
# ...or one long word on its own. An eight-letter string that is gibberish
# forwards and a dictionary word backwards is not a coincidence.
MIN_SOLO_TOKEN_LENGTH: Final[int] = 6

# Reversal is accepted only when it is clearly better, not merely better. A
# marginal gain on a short string is chance.
REVERSAL_MIN_SCORE: Final[float] = 0.5
REVERSAL_MIN_GAIN: Final[float] = 0.3

# Below this, a chunk is assumed to be an extraction failure rather than content.
# Deliberately low: ordinary prose scores 0.85-1.0, a table of abbreviations
# scores 0.3, and genuine garbage scores under 0.1.
LOW_QUALITY_THRESHOLD: Final[float] = 0.25

_WORD_RE: Final = re.compile(r"[A-Za-z]+")
_DEVANAGARI_RE: Final = re.compile(r"[\u0900-\u097f]")
_DIGIT_RE: Final = re.compile(r"\d")


@lru_cache(maxsize=1)
def wordlist() -> frozenset[str]:
    """The bundled word list, read once per process."""
    try:
        text = _WORDLIST_PATH.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - the file is committed
        return frozenset()
    return frozenset(line.strip() for line in text.splitlines() if line.strip())


def scoreable_tokens(text: str) -> list[str]:
    """The alphabetic tokens long enough to be evidence."""
    return [token.lower() for token in _WORD_RE.findall(text) if len(token) >= MIN_TOKEN_LENGTH]


def readability(text: str) -> float:
    """Share of scoreable tokens that are real English words, 0.0 to 1.0.

    Returns 0.0 for text with no scoreable tokens. Callers must check
    `has_enough_tokens` before treating a low score as a verdict - a fee table
    scores 0.0 and is not unreadable, it is numbers.
    """
    tokens = scoreable_tokens(text)
    if not tokens:
        return 0.0
    known = wordlist()
    return sum(1 for token in tokens if token in known) / len(tokens)


def has_enough_tokens(text: str) -> bool:
    return len(scoreable_tokens(text)) >= MIN_TOKENS_FOR_VERDICT


def _worth_reversing(tokens: list[str]) -> bool:
    if len(tokens) >= MIN_TOKENS_FOR_REVERSAL:
        return True
    return any(len(token) >= MIN_SOLO_TOKEN_LENGTH for token in tokens)


def repair_reversed(text: str) -> tuple[str, bool]:
    """Returns (text, repaired). Reverses the string when that reads far better.

    Applied per LINE or per table cell, never to a whole page: a PDF with one
    rotated header column has exactly that column reversed, and reversing the page
    would destroy everything else.
    """
    stripped = text.strip()
    # Both directions are considered: the reversed form is what we are judging,
    # and "ekatnI" alone has no long token while "Intake" does.
    if not stripped or not (
        _worth_reversing(scoreable_tokens(stripped))
        or _worth_reversing(scoreable_tokens(stripped[::-1]))
    ):
        return text, False

    forward = readability(stripped)
    backward = readability(stripped[::-1])
    if backward >= REVERSAL_MIN_SCORE and backward - forward >= REVERSAL_MIN_GAIN:
        return _reverse_preserving_whitespace(text), True
    return text, False


def _reverse_preserving_whitespace(text: str) -> str:
    """Reverses the characters, keeping the leading/trailing whitespace in place.

    The indentation of an extracted line carries layout information that the rest
    of the pipeline uses; reversing it moves a leading tab to the end of the line
    for no reason.
    """
    leading = text[: len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()) :]
    return f"{leading}{text.strip()[::-1]}{trailing}"


def is_low_quality(text: str) -> bool:
    """Whether a chunk looks like an extraction failure rather than content.

    Every exemption here exists because dropping real content is far worse than
    keeping one garbled chunk, and each has been seen on a real institute site.
    """
    stripped = text.strip()
    if not stripped:
        return True

    # Devanagari: a Marathi or Hindi chunk has few or no ASCII words and is
    # perfectly good content.
    devanagari = len(_DEVANAGARI_RE.findall(stripped))
    if devanagari >= 10 or (devanagari and devanagari >= len(_WORD_RE.findall(stripped))):
        return False

    # Mostly numbers: a fee table, an intake table, a cutoff list. The single most
    # valuable kind of chunk an institute has.
    digits = len(_DIGIT_RE.findall(stripped))
    letters = sum(1 for char in stripped if char.isalpha())
    if digits and digits >= letters:
        return False

    # Too short to judge: course codes, abbreviations, a one-line heading.
    if not has_enough_tokens(stripped):
        return False

    return readability(stripped) < LOW_QUALITY_THRESHOLD
