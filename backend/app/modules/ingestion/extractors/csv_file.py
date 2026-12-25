"""CSV extraction.

A CSV is the one format where the naive approach is actively harmful. Embedding
raw rows ("Java, 45000, 6 months") produces chunks that match nothing, because the
question a user asks is "how much is the Java course?" and the row never says the
word "fees" - the header does. So every row is rewritten as a record line that
repeats its headers:

    Course: Full Stack Java | Fees: 45000 | Duration: 6 months

Records are then grouped into table blocks with the header context restated, so a
chunk still makes sense in isolation.

Named csv_file rather than csv to avoid shadowing the standard library module for
anything importing it by path.
"""

from __future__ import annotations

import csv
import io
from typing import BinaryIO

from app.modules.ingestion.extractors.text import decode_bytes
from app.modules.ingestion.types import Block, ExtractedDocument, ExtractionError

# Beyond this a spreadsheet is a database export, not reference material - and
# 5,000 rows is already several hundred chunks. Truncation is reported in the job
# stats so the user is told rather than silently short-changed.
MAX_ROWS = 5000
# Records per table block. Enough for context, small enough that one block is
# comfortably inside the chunker's token budget.
RECORDS_PER_BLOCK = 20

# csv.Sniffer needs a sample; too small and it guesses wrongly on quoted fields.
_SNIFF_BYTES = 16384
_CANDIDATE_DELIMITERS = ",;\t|"


def _sniff_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        # Sniffer fails on single-column files and on some quoting styles. Fall
        # back to whichever candidate appears most on the first line - and to a
        # comma when none do, which is the right answer for one column.
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {d: first_line.count(d) for d in _CANDIDATE_DELIMITERS}
        best = max(counts, key=lambda d: counts[d])
        return best if counts[best] > 0 else ","


def _record_line(headers: list[str], row: list[str]) -> str:
    """One row as "Header: value | Header: value", skipping empty cells."""
    parts = [
        f"{header}: {value.strip()}"
        for header, value in zip(headers, row, strict=False)
        if value and value.strip()
    ]
    # Any column beyond the header row's width keeps its value but loses its name.
    if len(row) > len(headers):
        parts += [value.strip() for value in row[len(headers) :] if value and value.strip()]
    return " | ".join(parts)


def extract_csv(stream: BinaryIO, *, filename: str | None = None) -> ExtractedDocument:
    text, encoding = decode_bytes(stream.read())

    sample = text[:_SNIFF_BYTES]
    delimiter = _sniff_delimiter(sample)

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        rows = list(reader)
    except csv.Error as exc:
        raise ExtractionError(
            "corrupt_file",
            "We could not read this spreadsheet. Please re-save it as CSV and try again.",
        ) from exc

    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        raise ExtractionError("corrupt_file", "This spreadsheet has no rows.")

    headers = [cell.strip() or f"Column {i + 1}" for i, cell in enumerate(rows[0])]
    data_rows = rows[1:]

    truncated = len(data_rows) > MAX_ROWS
    if truncated:
        data_rows = data_rows[:MAX_ROWS]

    header_context = ", ".join(headers)
    blocks: list[Block] = []
    for start in range(0, len(data_rows), RECORDS_PER_BLOCK):
        group = data_rows[start : start + RECORDS_PER_BLOCK]
        lines = [line for row in group if (line := _record_line(headers, row))]
        if not lines:
            continue
        # The header context is repeated in every block so a chunk lifted out of
        # the document still says what its columns mean.
        body = f"Columns: {header_context}\n" + "\n".join(lines)
        blocks.append(Block(type="table", text=body))

    if not blocks:
        raise ExtractionError("corrupt_file", "This spreadsheet has a header row but no data.")

    return ExtractedDocument(
        title=filename,
        blocks=blocks,
        metadata={
            "encoding": encoding,
            "delimiter": delimiter,
            "columns": headers,
            "row_count": len(data_rows),
            "truncated": truncated,
            "truncated_at": MAX_ROWS if truncated else None,
        },
    )
