"""PDF extraction with pdfplumber, falling back to pypdfium2 per page.

Licensing note: pdfplumber (MIT) and pypdfium2 (Apache/BSD) only. PyMuPDF is
deliberately NOT used - it is AGPL, which would oblige us to publish the source of
this service to anyone we serve.

The hard part of a PDF is that it has no structure, only positioned glyphs. Five
things are therefore reconstructed here:

  * Tables, via pdfplumber's ruling/alignment detection, emitted as markdown. The
    text INSIDE a detected table's bounding box is then excluded from the prose
    pass, so a table's contents appear once rather than twice (once as a table and
    again as a run of orphaned words).
  * Repeated headers and footers - a running title or "Page 3 of 40" on every page
    is noise that would otherwise be embedded dozens of times and pollute
    retrieval. A line is dropped when it appears in the top or bottom band of more
    than half the pages.
  * Hyphenated line breaks: "admis-\nsion" is one word, and leaving it split means
    neither "admission" nor "admis" ever matches.
  * Paragraphs: a line break inside a paragraph is a layout artefact, so lines are
    joined until a blank line or an obvious break.
  * Character order. Some generators write rotated table headers as glyphs placed
    right-to-left, and extraction then yields them backwards: a real AICTE
    approval table produced `emiT traP/lluF` and `devorppA ekatnI`. Every line and
    every table cell is checked against a bundled word list and reversed when that
    reads far better. See `app/modules/ingestion/readability.py`; the repair count
    is reported in the document's metadata.

Scanned PDFs (images with no text layer) cannot be handled at all; they are
detected up front and rejected with a message a non-technical user can act on.
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, BinaryIO

import pdfplumber
import structlog

from app.modules.ingestion.readability import (
    has_enough_tokens,
    readability,
    repair_reversed,
)
from app.modules.ingestion.types import Block, BlockType, ExtractedDocument, ExtractionError

logger = structlog.get_logger(__name__)

# A page with less text than this is treated as having no text layer.
MIN_CHARS_PER_TEXT_PAGE = 50
# If more than this fraction of pages look empty, the document is a scan.
SCANNED_PAGE_RATIO = 0.5
# A line must appear in this fraction of pages' top/bottom band to count as a
# running header/footer.
REPEATED_LINE_RATIO = 0.5
# How much of a page's height counts as the header and footer bands.
HEADER_BAND = 0.12
FOOTER_BAND = 0.88
# Running-header detection needs several pages to be meaningful; on a 2-page
# document "appears on >50% of pages" would strip any line shared by both.
MIN_PAGES_FOR_REPEAT_DETECTION = 3

NEEDS_OCR_MESSAGE = (
    "This PDF looks scanned (images only). Text extraction for scanned files is "
    "coming soon - please upload a text-based PDF or DOCX."
)

# "admis-\nsion" -> "admission". Only when the next line starts lowercase: an
# uppercase start usually means a real hyphenated compound at a line end.
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n([a-z])")
# A line that is only digits, or "Page 3", "3 of 40", "- 3 -": page numbers vary
# per page so they never repeat verbatim, and must be matched by shape instead.
_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:page\s+)?[-–—\s]*\d+\s*(?:/|of|\|)?\s*\d*\s*[-–—\s]*$", re.IGNORECASE
)
# A bullet or numbered list item.
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*\u2022\u25cf\u25aa\u2023\u2043]|\d{1,2}[.)])\s+")

# A pdfplumber page scoring below this is retried with pypdfium2. The two
# libraries reconstruct text from the same glyphs by different rules, and on a
# page with an unusual font encoding one of them routinely succeeds where the
# other produces mojibake. Only the loser's text is discarded.
POOR_PAGE_SCORE = 0.55
# ...and the retry only wins if it is clearly better, for the same reason
# reversal does: a marginal difference is chance, and swapping extractors loses
# the table structure pdfplumber found.
RETRY_MIN_GAIN = 0.15

# pdfminer (under pdfplumber) logs a warning per unusual glyph on some files.
logging.getLogger("pdfminer").setLevel(logging.ERROR)


@dataclass
class ExtractionStats:
    """What the quality passes had to repair, reported in document metadata.

    Counted rather than merely logged because a PDF needing fifty repairs is a
    PDF worth looking at by hand, and the owner's "why does this answer look
    strange" is otherwise unanswerable.
    """

    reversed_lines: int = 0
    reversed_cells: int = 0
    pages_reextracted: int = 0

    @property
    def total_repairs(self) -> int:
        return self.reversed_lines + self.reversed_cells


def _repair_lines(text: str, stats: ExtractionStats) -> str:
    """Reverses any line of `text` that reads better backwards.

    Per line, never per page: a PDF with one rotated header column has exactly
    that column reversed, and reversing the page would destroy everything else.
    """
    out: list[str] = []
    for line in text.split("\n"):
        repaired, changed = repair_reversed(line)
        if changed:
            stats.reversed_lines += 1
        out.append(repaired)
    return "\n".join(out)


def _rows_to_markdown(rows: list[list[str | None]], stats: ExtractionStats) -> str:
    """Renders a pdfplumber table as a markdown table.

    The first row becomes the header. Cells are flattened to one line because a
    markdown table cell cannot contain a newline.

    Each cell is checked for reversal independently. That is the level the bug
    occurs at: in the observed case exactly three HEADER cells of one table were
    backwards and every data cell was fine, and the header cells are the ones
    that say what the numbers mean.
    """
    cleaned = []
    for row in rows:
        if not any(c for c in row):
            continue
        out_row = []
        for cell in row:
            flattened = " ".join((cell or "").split())
            repaired, changed = repair_reversed(flattened)
            if changed:
                stats.reversed_cells += 1
            out_row.append(repaired)
        cleaned.append(out_row)
    if not cleaned:
        return ""

    width = max(len(row) for row in cleaned)
    padded = [row + [""] * (width - len(row)) for row in cleaned]
    header, *body = padded

    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _words_outside(page: Any, table_boxes: list[tuple[float, float, float, float]]) -> str:
    """The page's text with every detected table's area removed.

    Done by filtering extracted WORDS by their position rather than by cropping
    the page: a table's bounding box usually overlaps the prose above and below
    it, so cropping would lose that prose, while filtering only drops words whose
    own centre falls inside a table.
    """
    words = page.extract_words(use_text_flow=False, keep_blank_chars=False)
    if not table_boxes:
        return page.extract_text() or ""

    kept = []
    for word in words:
        cx = (word["x0"] + word["x1"]) / 2
        cy = (word["top"] + word["bottom"]) / 2
        if any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in table_boxes):
            continue
        kept.append(word)

    # Rebuild lines from the surviving words by grouping on their vertical
    # position (within a couple of points, to tolerate baseline wobble).
    lines: dict[int, list[Any]] = {}
    for word in kept:
        lines.setdefault(round(word["top"] / 3), []).append(word)

    out = []
    for key in sorted(lines):
        row = sorted(lines[key], key=lambda w: w["x0"])
        out.append(" ".join(w["text"] for w in row))
    return "\n".join(out)


def _band_lines(page: Any) -> tuple[list[str], list[str]]:
    """The lines in the page's header band and footer band.

    Used only to decide what repeats across pages; the split is positional so a
    body line that happens to match a header elsewhere is not dropped.
    """
    height = float(page.height or 1)
    header_cut = height * HEADER_BAND
    footer_cut = height * FOOTER_BAND

    header: list[str] = []
    footer: list[str] = []
    for word in page.extract_words(use_text_flow=False):
        if word["top"] <= header_cut:
            header.append(word["text"])
        elif word["top"] >= footer_cut:
            footer.append(word["text"])

    # Compare whole band contents as one line each: a two-line running footer is
    # one repeated thing, and matching per-word would strip ordinary words too.
    return (
        [" ".join(header).strip()] if header else [],
        [" ".join(footer).strip()] if footer else [],
    )


def _repeated_bands(band_lines: list[list[str]], page_count: int) -> set[str]:
    """Band contents that appear on more than REPEATED_LINE_RATIO of pages."""
    if page_count < MIN_PAGES_FOR_REPEAT_DETECTION:
        return set()
    counts: Counter[str] = Counter()
    for lines in band_lines:
        for line in {line for line in lines if line}:
            counts[line] += 1
    threshold = page_count * REPEATED_LINE_RATIO
    return {line for line, count in counts.items() if count > threshold}


def _strip_repeated(text: str, repeated: set[str]) -> str:
    """Removes running headers/footers and bare page numbers from a page's text."""
    kept = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if stripped in repeated or _PAGE_NUMBER_RE.match(stripped):
            continue
        # A repeated band may have been one visual line that extraction split in
        # two; drop a line that is wholly contained in a repeated band.
        if any(stripped in band and len(stripped) > 3 for band in repeated):
            continue
        kept.append(stripped)
    return "\n".join(kept)


def _join_paragraph_lines(text: str) -> str:
    """Repairs hyphenation, then joins wrapped lines into paragraphs.

    A single newline inside a paragraph is a layout artefact of the page width; a
    blank line, or a line that starts a list item, is a real break.
    """
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    paragraphs: list[list[str]] = [[]]
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if paragraphs[-1]:
                paragraphs.append([])
            continue
        # A list item always begins its own block.
        if _LIST_ITEM_RE.match(stripped) and paragraphs[-1]:
            paragraphs.append([stripped])
            continue
        paragraphs[-1].append(stripped)

    return "\n\n".join(" ".join(lines) for lines in paragraphs if lines)


def _blocks_from_page_text(text: str, page_number: int) -> list[Block]:
    """Splits a page's prose into paragraph and list blocks."""
    blocks: list[Block] = []
    for chunk in _join_paragraph_lines(text).split("\n\n"):
        body = chunk.strip()
        if not body:
            continue
        kind: BlockType = "list" if _LIST_ITEM_RE.match(body) else "paragraph"
        blocks.append(Block(type=kind, text=body, page=page_number))
    return blocks


def _page_text_with_fallback(
    page: Any, raw_bytes: bytes, index: int, stats: ExtractionStats
) -> tuple[str, list[Block]]:
    """A page's prose and its table blocks, falling back to pypdfium2.

    Two different fallbacks, for two different failures:

    * pdfplumber RAISES on a minority of real-world pages (broken font programs,
      malformed content streams). One bad page should cost its tables, not the
      whole document, so we take plain text and give up on structure.
    * pdfplumber SUCCEEDS but returns text that does not read as language. That is
      the more dangerous case, because nothing fails and the rubbish is indexed.
      The page is re-extracted with pypdfium2 and the better-scoring text kept.
      Tables are kept either way: a table's cells are scored and repaired in
      `_rows_to_markdown`, and pypdfium2 finds no tables at all, so discarding
      them would trade one problem for a worse one.
    """
    try:
        tables = page.find_tables()
        boxes = [tuple(float(v) for v in table.bbox) for table in tables]
        table_blocks = [
            Block(type="table", text=markdown, page=index + 1)
            for table in tables
            if (markdown := _rows_to_markdown(table.extract(), stats))
        ]
        prose = _words_outside(page, boxes)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 - any pdfplumber failure, by design
        logger.warning("pdf_page_fallback", page=index + 1, error=str(exc))
        return _repair_lines(_pypdfium_page_text(raw_bytes, index), stats), []

    prose = _repair_lines(prose, stats)
    score = readability(prose)
    if has_enough_tokens(prose) and score < POOR_PAGE_SCORE:
        alternative = _repair_lines(_pypdfium_page_text(raw_bytes, index), stats)
        if readability(alternative) - score >= RETRY_MIN_GAIN:
            logger.info(
                "pdf_page_reextracted",
                page=index + 1,
                pdfplumber_score=round(score, 2),
                pypdfium_score=round(readability(alternative), 2),
            )
            stats.pages_reextracted += 1
            return alternative, table_blocks
    return prose, table_blocks


def _pypdfium_page_text(raw_bytes: bytes, index: int) -> str:
    try:
        import pypdfium2

        pdf = pypdfium2.PdfDocument(raw_bytes)
        try:
            text: str = pdf[index].get_textpage().get_text_range()
            return text
        finally:
            pdf.close()
    except Exception as exc:  # noqa: BLE001 - the fallback's own failure
        logger.warning("pdf_page_fallback_failed", page=index + 1, error=str(exc))
        return ""


def extract_pdf(stream: BinaryIO, *, filename: str | None = None) -> ExtractedDocument:
    raw_bytes = stream.read()
    if not raw_bytes:
        raise ExtractionError("corrupt_file", "This file is empty.")

    try:
        pdf = pdfplumber.open(io.BytesIO(raw_bytes))
    except Exception as exc:  # noqa: BLE001 - anything pdfplumber cannot open
        raise ExtractionError(
            "corrupt_file",
            "We could not open this PDF. It may be damaged or password-protected. "
            "Try opening it on your computer and saving a fresh copy.",
        ) from exc

    try:
        pages = list(pdf.pages)
        if not pages:
            raise ExtractionError("corrupt_file", "This PDF has no pages.")

        # Pass 1: raw text and band contents per page, used for both the scanned
        # check and running-header detection. Both need every page before any
        # block can be emitted.
        page_texts: list[str] = []
        page_tables: list[list[Block]] = []
        header_bands: list[list[str]] = []
        footer_bands: list[list[str]] = []

        stats = ExtractionStats()
        for index, page in enumerate(pages):
            text, tables = _page_text_with_fallback(page, raw_bytes, index, stats)
            page_texts.append(text)
            page_tables.append(tables)
            header: list[str] = []
            footer: list[str] = []
            # A page that fell back to pypdfium2 has no word boxes to band, so it
            # simply contributes nothing to running-header detection.
            with contextlib.suppress(Exception):
                header, footer = _band_lines(page)
            header_bands.append(header)
            footer_bands.append(footer)

        # Count table text too: a page that is nothing but a table has a text
        # layer, and must not be mistaken for a scan.
        def page_chars(i: int) -> int:
            return len(page_texts[i]) + sum(len(b.text) for b in page_tables[i])

        empty_pages = sum(1 for i in range(len(pages)) if page_chars(i) < MIN_CHARS_PER_TEXT_PAGE)
        if empty_pages > len(pages) * SCANNED_PAGE_RATIO:
            raise ExtractionError("needs_ocr", NEEDS_OCR_MESSAGE)

        repeated = _repeated_bands(header_bands, len(pages)) | _repeated_bands(
            footer_bands, len(pages)
        )

        # Pass 2: emit blocks.
        blocks: list[Block] = []
        for index in range(len(pages)):
            cleaned = _strip_repeated(page_texts[index], repeated)
            blocks.extend(_blocks_from_page_text(cleaned, index + 1))
            blocks.extend(page_tables[index])

        title = (pdf.metadata or {}).get("Title") or None
        return ExtractedDocument(
            title=str(title) if title else filename,
            blocks=blocks,
            metadata={
                "page_count": len(pages),
                "repeated_lines_removed": sorted(repeated),
                "empty_pages": empty_pages,
                "reversed_lines_repaired": stats.reversed_lines,
                "reversed_cells_repaired": stats.reversed_cells,
                "pages_reextracted": stats.pages_reextracted,
            },
        )
    finally:
        pdf.close()
