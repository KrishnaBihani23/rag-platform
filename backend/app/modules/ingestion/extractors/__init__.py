"""Format-specific extraction, all producing the same ExtractedDocument.

`extract` is the only entry point callers need: give it a file and the sniffed
kind, get blocks back.
"""

from __future__ import annotations

from typing import BinaryIO

from app.modules.ingestion.extractors.csv_file import extract_csv
from app.modules.ingestion.extractors.docx import extract_docx
from app.modules.ingestion.extractors.normalize import normalize_document
from app.modules.ingestion.extractors.pdf import extract_pdf
from app.modules.ingestion.extractors.text import extract_markdown, extract_text
from app.modules.ingestion.types import ExtractedDocument, ExtractionError

__all__ = [
    "ExtractedDocument",
    "ExtractionError",
    "extract",
    "extract_csv",
    "extract_docx",
    "extract_markdown",
    "extract_pdf",
    "extract_text",
]

_EXTRACTORS = {
    "pdf": extract_pdf,
    "docx": extract_docx,
    "txt": extract_text,
    "md": extract_markdown,
    "csv": extract_csv,
}


def extract(stream: BinaryIO, kind: str, *, filename: str | None = None) -> ExtractedDocument:
    """Extracts `kind` from `stream` and normalises the result.

    Normalisation is applied here rather than in each extractor so that every
    format is guaranteed to get it - including any extractor added later.
    """
    extractor = _EXTRACTORS.get(kind)
    if extractor is None:
        raise ExtractionError(
            "unsupported_content",
            f"We cannot read {kind!r} files yet. Please upload a PDF, Word, text, "
            "Markdown or CSV file.",
        )
    return normalize_document(extractor(stream, filename=filename))
