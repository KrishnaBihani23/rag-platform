"""Deciding whether a retrieved chunk is the one the question needed.

NEVER BY CHUNK ID. That is the whole design, and it is worth being explicit about
why, because matching by id is the obvious thing to do and it is wrong.

A dataset is generated from the chunks that exist today. Tuning the chunker is
one of the experiments this framework exists to run - change the target size and
every chunk id in the knowledge base is replaced. A dataset keyed on ids would
score zero against the very change it was built to evaluate, and the experiment
would look like a catastrophic regression instead of a re-index.

So ground truth is an exact SPAN of supporting text, and a retrieved chunk counts
as relevant when its text contains that span. Re-chunk however you like: as long
as some chunk still contains the sentence that answers the question, retrieval is
still finding the right thing.

Normalisation is deliberately aggressive about whitespace and typography, because
those are exactly what differ between two extractions of the same document - a
table re-flowed, a line wrapped differently, a curly quote from one parser and a
straight quote from another - and not at all about words.
"""

from __future__ import annotations

import re
import unicodedata

# Typographic variants that two extractors of the same PDF will disagree about.
_TRANSLATIONS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lowercase, single-spaced, with typography flattened.

    Punctuation is KEPT: dropping it would let "fee 45000" match a chunk that
    says "fee: 45,000" and also one that merely lists both numbers separately,
    and the second is a false positive that would silently inflate every
    retrieval metric.
    """
    folded = unicodedata.normalize("NFKC", text).translate(_TRANSLATIONS)
    return _WHITESPACE_RE.sub(" ", folded).strip().lower()


def quote_is_supported_by(quote: str, chunk_text: str) -> bool:
    """True when this chunk contains the supporting span."""
    if not quote or not quote.strip():
        return False
    return normalise(quote) in normalise(chunk_text)


def is_exact_substring(quote: str, source_text: str) -> bool:
    """Validation for a generated quote, before the item is ever stored.

    A model asked for "an exact substring" will cheerfully paraphrase, and a
    fabricated quote poisons the dataset permanently - every future run measures
    retrieval against a sentence that exists nowhere in the corpus, so the metric
    reads as a retrieval failure forever. Checked after whitespace normalisation
    only, since the model reproducing a line break differently is not a
    fabrication.
    """
    return quote_is_supported_by(quote, source_text)


def relevant_positions(quote: str, texts: list[str]) -> list[int]:
    """1-based positions in a ranked list whose chunk contains the quote.

    A list, not a single position: one span can legitimately appear in more than
    one chunk once overlap is on, and NDCG needs all of them.
    """
    return [
        position
        for position, text in enumerate(texts, start=1)
        if quote_is_supported_by(quote, text)
    ]
