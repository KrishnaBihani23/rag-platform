"""Reversed and garbled PDF text: detecting it, repairing it, and not over-reaching.

The case this exists for: an AICTE approval table extracted with its column
headers in reverse character order, two of which then filled five context slots
in one answer. The headers are the part of a table that says what the numbers
MEAN, so losing them is worse than losing the table.

The second half of this file is about restraint. A readability score is a test
for English, and an institute's most valuable content is frequently not English
- a Marathi page, a fee table that is almost all digits, a row of course codes.
Every one of those scores badly and every one of them must survive.
"""

from __future__ import annotations

import io

import pytest

from app.modules.ingestion.chunking import chunk_flags
from app.modules.ingestion.extractors.pdf import extract_pdf
from app.modules.ingestion.readability import (
    LOW_QUALITY_THRESHOLD,
    is_low_quality,
    readability,
    repair_reversed,
)
from app.modules.retrieval.hybrid import LOW_QUALITY_FLAG
from tests.ingestion.fixtures import pdf_with_reversed_table_headers, pdf_with_table

# --- B1: reversal ---------------------------------------------------------


@pytest.mark.parametrize(
    ("backwards", "forwards"),
    [
        ("emiT traP/lluF", "Full/Part Time"),
        ("devorppA ekatnI", "Intake Approved"),
        ("noitaroballoC ngieroF", "Foreign Collaboration"),
        ("emaN esruoC", "Course Name"),
        ("snoissimdA fo edoM", "Mode of Admissions"),
    ],
)
def test_a_reversed_table_header_is_turned_back_round(backwards: str, forwards: str) -> None:
    repaired, changed = repair_reversed(backwards)
    assert changed is True
    assert repaired == forwards


@pytest.mark.parametrize(
    "text",
    [
        "Full/Part Time",
        "Intake Approved",
        "The institute was established in 1983 and is affiliated to the university",
        "Tuition fee per year Rs. 1,25,000 Development fee Rs. 15,000",
        "CSE IT ENTC",
        "hello",
        "",
    ],
)
def test_text_that_is_already_the_right_way_round_is_left_alone(text: str) -> None:
    repaired, changed = repair_reversed(text)
    assert changed is False
    assert repaired == text


def test_the_indentation_of_a_repaired_line_stays_where_it_was() -> None:
    repaired, changed = repair_reversed("   devorppA ekatnI  ")
    assert changed is True
    assert repaired == "   Intake Approved  "


def test_the_whole_pdf_comes_out_readable() -> None:
    """End to end: the headers are words, the body is untouched, it is counted."""
    extracted = extract_pdf(io.BytesIO(pdf_with_reversed_table_headers()), filename="eoa.pdf")
    text = "\n".join(block.text for block in extracted.blocks)

    assert "Full/Part Time" in text
    assert "Intake Approved" in text
    assert "Foreign Collaboration" in text
    # And the backwards forms are gone.
    assert "emiT traP/lluF" not in text
    assert "devorppA ekatnI" not in text

    # The body was already fine and must not have been touched.
    assert "The sanctioned intake for each programme" in text
    assert "Computer Engineering" in text
    assert "180" in text

    repairs = extracted.metadata["reversed_cells_repaired"]
    assert isinstance(repairs, int)
    assert repairs >= 3, extracted.metadata


def test_an_ordinary_table_pdf_needs_no_repairs_at_all() -> None:
    extracted = extract_pdf(io.BytesIO(pdf_with_table()), filename="fees.pdf")
    assert extracted.metadata["reversed_cells_repaired"] == 0
    assert extracted.metadata["reversed_lines_repaired"] == 0


# --- B3: the low-quality filter and its exemptions -------------------------


def test_genuine_extraction_garbage_is_flagged_and_kept_out_of_retrieval() -> None:
    garbage = "xqzf mnbvt plkjh wrtyu zxcvb qwert hjklp vbnmq"
    assert readability(garbage) < LOW_QUALITY_THRESHOLD
    assert is_low_quality(garbage) is True
    assert chunk_flags(garbage) == [LOW_QUALITY_FLAG]


@pytest.mark.parametrize(
    ("label", "text"),
    [
        (
            "marathi",
            "\u092a\u0941\u0923\u0947 \u0907\u0928\u094d\u0938\u094d\u091f\u093f\u091f\u094d"
            "\u092f\u0942\u091f \u0911\u092b \u0915\u0949\u092e\u094d\u092a\u094d\u092f\u0941"
            "\u091f\u0930 \u091f\u0947\u0915\u094d\u0928\u0949\u0932\u0949\u091c\u0940 \u0939"
            "\u0947 \u092a\u0941\u0923\u094d\u092f\u093e\u0924\u0940\u0932 \u090f\u0915 "
            "\u0905\u0917\u094d\u0930\u0917\u0923\u094d\u092f \u092e\u0939\u093e\u0935"
            "\u093f\u0926\u094d\u092f\u093e\u0932\u092f \u0906\u0939\u0947",
        ),
        ("a numeric fee table", "2026-27 | 1,25,000 | 85,000 | 12 | 180 | 2027-28 | 1,32,000"),
        ("a fee table with labels", "Tuition 125000 Development 15000 Library 5000 Total 145000"),
        ("course codes", "CSE IT ENTC AIDS MBA MCA"),
        ("a short heading", "Fee Structure"),
        ("a phone number", "+91 20 2437 1101"),
    ],
)
def test_content_that_is_not_english_prose_is_never_flagged(label: str, text: str) -> None:
    """Dropping a real answer is far worse than keeping one garbled chunk."""
    assert is_low_quality(text) is False, label
    assert chunk_flags(text) == [], label


def test_a_flagged_chunk_is_excluded_by_the_retrieval_filter_itself() -> None:
    from app.modules.retrieval.hybrid import EXCLUDED_FLAGS, INJECTION_FLAG

    assert LOW_QUALITY_FLAG in EXCLUDED_FLAGS
    assert INJECTION_FLAG in EXCLUDED_FLAGS


# --- the word list ---------------------------------------------------------


def test_the_word_list_is_bundled_and_needs_no_network() -> None:
    from app.modules.ingestion.readability import wordlist

    words = wordlist()
    assert len(words) >= 40000
    # The vocabulary an institute's own documents use.
    for word in ("intake", "approved", "eligibility", "collaboration", "sanctioned"):
        assert word in words, word
