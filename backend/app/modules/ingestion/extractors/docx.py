"""DOCX extraction with python-docx.

Unlike a PDF, a .docx already knows its own structure - the work here is reading
it in the right ORDER. python-docx exposes `document.paragraphs` and
`document.tables` as two separate lists, so using them loses the interleaving: a
document of "intro, table, conclusion" comes out as "intro, conclusion, table".
The body's XML children are walked instead, which is the only way to see
paragraphs and tables in document order.

Style names carry the structure: "Title" and "Heading N" become heading blocks,
"List Paragraph" (and the list-numbering properties) become list blocks.

Macros are never executed - python-docx only reads the document part of the zip
and has no VBA interpreter. A .docm's macro stream is simply ignored.
"""

from __future__ import annotations

import io
import re
from typing import Any, BinaryIO

from docx import Document as open_docx
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.modules.ingestion.types import Block, ExtractedDocument, ExtractionError

_HEADING_RE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)
# Word's own list style, plus the localised variants we are likely to meet.
_LIST_STYLE_RE = re.compile(r"list\s*(paragraph|bullet|number)", re.IGNORECASE)


def _heading_level(style_name: str) -> int | None:
    """The heading level for a style name, or None if it is not a heading."""
    name = (style_name or "").strip()
    if name.lower() == "title":
        return 1
    match = _HEADING_RE.match(name)
    if not match:
        return None
    # Word allows Heading 7-9; the Block contract stops at 6, so deeper headings
    # are clamped rather than rejected.
    return min(int(match.group(1)), 6)


def _style_name(paragraph: Paragraph) -> str:
    """A paragraph's style name. Word always writes one, but python-docx types the
    style as optional because a malformed document can omit it."""
    style = paragraph.style
    return (style.name or "") if style is not None else ""


def _is_list_paragraph(paragraph: Paragraph) -> bool:
    if _LIST_STYLE_RE.search(_style_name(paragraph)):
        return True
    # A paragraph can also be a list item without a list STYLE, by carrying
    # numbering properties (w:numPr) directly - which is what Word writes when a
    # user clicks the bullet button on body text.
    properties = paragraph._element.find(qn("w:pPr"))
    return properties is not None and properties.find(qn("w:numPr")) is not None


def _table_to_markdown(table: Table) -> str:
    """Renders a table as markdown, first row as the header."""
    rows = [[" ".join(cell.text.split()) for cell in row.cells] for row in table.rows]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""

    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    header, *body = padded

    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _iter_body(document: DocxDocument) -> list[Any]:
    """Paragraphs and tables of the document body, in document order."""
    body = document.element.body
    items: list[Any] = []
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            items.append(Paragraph(child, document))
        elif child.tag == qn("w:tbl"):
            items.append(Table(child, document))
    return items


def extract_docx(stream: BinaryIO, *, filename: str | None = None) -> ExtractedDocument:
    raw = stream.read()
    if not raw:
        raise ExtractionError("corrupt_file", "This file is empty.")

    try:
        document = open_docx(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001 - anything python-docx cannot open
        raise ExtractionError(
            "corrupt_file",
            "We could not open this Word file. It may be damaged, or saved in an "
            "older .doc format - please re-save it as .docx and try again.",
        ) from exc

    blocks: list[Block] = []
    title: str | None = None
    pending_list: list[str] = []

    def flush_list() -> None:
        """Consecutive list paragraphs become ONE list block: a bullet on its own
        is rarely meaningful, and keeping a list together stops the chunker from
        splitting it mid-item."""
        if pending_list:
            blocks.append(Block(type="list", text="\n".join(pending_list)))
            pending_list.clear()

    for item in _iter_body(document):
        if isinstance(item, Table):
            flush_list()
            markdown = _table_to_markdown(item)
            if markdown:
                blocks.append(Block(type="table", text=markdown))
            continue

        text = item.text.strip()
        if not text:
            flush_list()
            continue

        level = _heading_level(_style_name(item))
        if level is not None:
            flush_list()
            if title is None and _style_name(item).strip().lower() == "title":
                title = text
            blocks.append(Block(type="heading", text=text, level=level))
            continue

        if _is_list_paragraph(item):
            pending_list.append(text)
            continue

        flush_list()
        blocks.append(Block(type="paragraph", text=text))

    flush_list()

    core = document.core_properties
    if title is None:
        title = (core.title or "").strip() or None

    return ExtractedDocument(
        title=title or filename,
        blocks=blocks,
        metadata={
            "author": (core.author or "").strip() or None,
            "paragraph_count": sum(1 for b in blocks if b.type == "paragraph"),
            "table_count": sum(1 for b in blocks if b.type == "table"),
        },
    )
