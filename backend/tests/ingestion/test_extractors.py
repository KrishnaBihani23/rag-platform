"""Test group 1: extractors.

Each test names the specific reconstruction it is checking, because for an
extractor "it ran without raising" is almost no information - the interesting
failures all produce plausible-looking but wrong blocks.
"""

from __future__ import annotations

import io

import pytest

from app.modules.ingestion.extractors import extract
from app.modules.ingestion.types import ExtractionError
from tests.ingestion import fixtures


def _extract(content: bytes, kind: str, filename: str | None = None):  # type: ignore[no-untyped-def]
    return extract(io.BytesIO(content), kind, filename=filename)


# --- DOCX -----------------------------------------------------------------------


def test_docx_keeps_heading_paragraph_and_table_in_document_order() -> None:
    """The regression this guards: python-docx exposes paragraphs and tables as
    two separate lists, so the obvious implementation reports the table last."""
    document = _extract(fixtures.docx_interleaved(), "docx", "courses.docx")
    kinds = [block.type for block in document.blocks]

    assert kinds[0] == "heading"
    assert kinds[1] == "paragraph"
    assert kinds[2] == "table", f"table should be third, got order {kinds}"

    table_index = kinds.index("table")
    following = kinds[table_index + 1 :]
    assert "paragraph" in following, "the paragraph after the table must still follow it"

    # The paragraph that follows the table in the document follows it here too.
    texts = [block.text for block in document.blocks]
    assert texts.index("Fees may be paid in three instalments.") > table_index


def test_docx_headings_carry_their_level() -> None:
    document = _extract(fixtures.docx_with_nested_headings(), "docx", "nested.docx")
    headings = [(b.text, b.level) for b in document.blocks if b.type == "heading"]
    assert ("Courses", 1) in headings
    assert ("Full Stack Java", 2) in headings
    assert ("Fees", 3) in headings


def test_docx_list_paragraphs_become_one_list_block() -> None:
    document = _extract(fixtures.docx_interleaved(), "docx", "courses.docx")
    lists = [block for block in document.blocks if block.type == "list"]
    assert len(lists) == 1, "consecutive bullets should group into a single block"
    assert "Class 12 marksheet" in lists[0].text
    assert "Two photographs" in lists[0].text


def test_docx_table_is_rendered_as_markdown_with_a_header_row() -> None:
    document = _extract(fixtures.docx_interleaved(), "docx", "courses.docx")
    table = next(block for block in document.blocks if block.type == "table")
    lines = table.text.split("\n")
    assert lines[0].startswith("| Course")
    assert set(lines[1].replace("|", "").strip()) <= set("-: ")
    assert "| Full Stack Java | 45000 |" in table.text


def test_corrupt_docx_fails_permanently_with_a_friendly_message() -> None:
    with pytest.raises(ExtractionError) as caught:
        _extract(b"this is not a docx at all", "docx", "broken.docx")
    assert caught.value.code == "corrupt_file"
    assert "Word" in caught.value.message


# --- PDF ---------------------------------------------------------------------------


def test_pdf_repeated_header_and_footer_are_removed() -> None:
    document = _extract(fixtures.pdf_with_running_header_and_footer(pages=4), "pdf", "p.pdf")
    body = "\n".join(block.text for block in document.blocks)

    assert (
        "Sunrise Institute of Technology" not in body
    ), "a running header on every page is noise and must not be embedded four times"
    assert "Page 1 of 4" not in body
    # The per-page body text survives.
    assert "Body paragraph number 1 begins here." in body
    assert "unique to page 4" in body


def test_pdf_hyphenated_line_break_is_joined_back_into_one_word() -> None:
    document = _extract(fixtures.pdf_with_hyphenated_break(), "pdf", "hyphen.pdf")
    body = " ".join(block.text for block in document.blocks)

    assert "admission" in body, f"expected the word to be rejoined, got: {body!r}"
    assert "admis- sion" not in body
    assert "admis-\nsion" not in body


def test_pdf_table_text_is_not_duplicated_in_the_prose() -> None:
    """A detected table is emitted as a markdown table; the same cells must not
    ALSO appear as loose words in a paragraph."""
    document = _extract(fixtures.pdf_with_table(), "pdf", "fees.pdf")

    tables = [block for block in document.blocks if block.type == "table"]
    assert tables, "the ruled table should have been detected"
    assert "Full Stack Java" in tables[0].text

    prose = " ".join(block.text for block in document.blocks if block.type != "table")
    assert "45000" not in prose, f"table values leaked into the prose: {prose!r}"
    assert "Full Stack Java" not in prose
    # Prose that is genuinely outside the table is still kept.
    assert "refund policy" in prose


def test_pdf_with_no_text_layer_is_reported_as_needing_ocr() -> None:
    with pytest.raises(ExtractionError) as caught:
        _extract(fixtures.pdf_image_only(pages=3), "pdf", "scan.pdf")

    assert caught.value.code == "needs_ocr"
    assert "scanned" in caught.value.message.lower()
    # The message is shown to an institute owner verbatim, so it must say what to
    # do next rather than just what went wrong.
    assert "text-based PDF" in caught.value.message


def test_pdf_records_its_page_count() -> None:
    document = _extract(fixtures.pdf_with_running_header_and_footer(pages=5), "pdf", "p.pdf")
    assert document.metadata["page_count"] == 5
    assert all(block.page is not None for block in document.blocks)


def test_corrupt_pdf_fails_permanently() -> None:
    with pytest.raises(ExtractionError) as caught:
        _extract(b"%PDF-1.4 but then nothing valid at all", "pdf", "broken.pdf")
    assert caught.value.code in {"corrupt_file", "needs_ocr"}


# --- CSV -----------------------------------------------------------------------------


def test_csv_rows_become_records_that_repeat_their_headers() -> None:
    """The whole reason CSV gets special treatment: a bare row never contains the
    word a user searches for - the header does."""
    document = _extract(fixtures.csv_courses(rows=3), "csv", "courses.csv")

    assert all(block.type == "table" for block in document.blocks)
    body = "\n".join(block.text for block in document.blocks)

    assert "Course: Course 0 | Fees: 10000 | Duration: 1 months" in body
    assert "Columns: Course, Fees, Duration" in body, "header context must be restated per block"
    assert document.metadata["row_count"] == 3


def test_csv_sniffs_a_semicolon_delimiter() -> None:
    content = b"Course;Fees\nJava;45000\nPython;35000\n"
    document = _extract(content, "csv", "semi.csv")
    assert document.metadata["delimiter"] == ";"
    assert "Course: Java | Fees: 45000" in document.blocks[0].text


def test_csv_is_capped_and_says_so() -> None:
    from app.modules.ingestion.extractors.csv_file import MAX_ROWS

    rows = b"Name,Value\n" + b"".join(f"row{i},{i}\n".encode() for i in range(MAX_ROWS + 50))
    document = _extract(rows, "csv", "big.csv")

    assert document.metadata["truncated"] is True
    assert document.metadata["row_count"] == MAX_ROWS
    assert document.metadata["truncated_at"] == MAX_ROWS


def test_csv_with_only_a_header_row_fails() -> None:
    with pytest.raises(ExtractionError) as caught:
        _extract(b"Course,Fees\n", "csv", "empty.csv")
    assert caught.value.code == "corrupt_file"


# --- text and markdown ------------------------------------------------------------------


def test_utf8_hindi_text_decodes_correctly() -> None:
    document = _extract(fixtures.text_hindi_utf8(), "txt", "prospectus.txt")
    body = "\n".join(block.text for block in document.blocks)

    assert document.metadata["encoding"] == "utf-8"
    assert "प्रवेश प्रक्रिया" in body
    assert "45000" in body
    # Mojibake would show up as these replacement artefacts.
    assert "\ufffd" not in body


def test_windows_1252_text_decodes_correctly() -> None:
    """These bytes are invalid UTF-8, so a naive decode raises rather than
    silently producing the wrong characters."""
    raw = fixtures.text_windows_1252()
    with pytest.raises(UnicodeDecodeError):
        raw.decode("utf-8")

    document = _extract(raw, "txt", "message.txt")
    body = "\n".join(block.text for block in document.blocks)

    assert document.metadata["encoding"] != "utf-8"
    assert "Principal" in body
    assert "proud" in body
    assert "\ufffd" not in body


def test_markdown_hash_lines_become_headings() -> None:
    document = _extract(fixtures.markdown_document(), "md", "readme.md")
    headings = [(b.text, b.level) for b in document.blocks if b.type == "heading"]

    assert ("Sunrise Institute", 1) in headings
    assert ("Courses", 2) in headings
    assert ("Fees", 3) in headings
    assert document.title == "Sunrise Institute"

    lists = [block for block in document.blocks if block.type == "list"]
    assert lists and "Full Stack Java: 45000" in lists[0].text


def test_an_empty_file_fails_rather_than_producing_an_empty_document() -> None:
    with pytest.raises(ExtractionError) as caught:
        _extract(b"", "txt", "empty.txt")
    assert caught.value.code == "corrupt_file"


# --- normalisation ------------------------------------------------------------------------


def test_normalisation_folds_compatibility_characters_and_strips_controls() -> None:
    """NFKC matters because PDFs are full of ligatures: without it, "office"
    extracted as "oﬃce" never matches a query for "office"."""
    raw = "The o\ufb03ce is open.\u200b\u200b\n\nSecond\t\tparagraph   here.\n".encode()
    document = _extract(raw, "txt", "ligature.txt")
    body = "\n".join(block.text for block in document.blocks)

    assert "office" in body
    assert "\ufb03" not in body
    assert "\u200b" not in body
    assert "  " not in body, "runs of whitespace should be collapsed"


def test_unsupported_kind_is_rejected_before_any_parsing() -> None:
    with pytest.raises(ExtractionError) as caught:
        _extract(b"anything", "xlsx", "sheet.xlsx")
    assert caught.value.code == "unsupported_content"
