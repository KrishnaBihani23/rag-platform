"""The one intermediate format every extractor produces and the chunker consumes.

This is the seam that keeps the pipeline honest. The chunker only ever sees
Blocks - never a PDF, a DOCX or an HTML page - so adding the website crawler
later means writing one more extractor that emits these same Blocks, with no
change to chunking, embedding or indexing. It is also why chunking can be tested
without any file fixtures at all.

A Block is deliberately coarse. Four types cover everything retrieval needs to
know about structure:

  heading    - starts a new section; `level` (1-6) nests it
  paragraph  - ordinary prose
  list       - a bullet/numbered list, already rendered as markdown
  table      - a table, already rendered as a markdown table

Tables and lists arrive pre-rendered as markdown rather than as structured cells
because that is the form an LLM reads best, and because it keeps this format from
growing a cell/row/span model that every extractor would have to agree on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

type BlockType = Literal["heading", "paragraph", "list", "table"]

# The source kinds that can produce a document. Stored in chunk metadata so
# retrieval can tell a crawled page from an uploaded file.
type SourceType = Literal["file", "website"]


@dataclass(frozen=True)
class Block:
    """One structural unit of a document, in reading order."""

    type: BlockType
    text: str
    # Heading depth, 1-6. None for every other block type.
    level: int | None = None
    # 1-based page number where the block starts. None where the format has no
    # pages (docx, txt, md, csv, html).
    page: int | None = None

    def __post_init__(self) -> None:
        if self.type == "heading" and self.level is None:
            raise ValueError("heading blocks must carry a level")
        if self.level is not None and not 1 <= self.level <= 6:
            raise ValueError(f"heading level out of range: {self.level}")


@dataclass(frozen=True)
class ExtractedDocument:
    """What an extractor returns: a title, free-form metadata, and blocks."""

    title: str | None
    blocks: list[Block]
    # Format-specific facts worth keeping: page_count, row_count, encoding,
    # truncated, and so on. Surfaced in the job stats, never in chunk text.
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def character_count(self) -> int:
        return sum(len(block.text) for block in self.blocks)


class ExtractionError(Exception):
    """A file that cannot be turned into blocks.

    `code` is a stable, machine-readable reason ("needs_ocr", "corrupt_file",
    "unsupported_content") and `message` is written for an institute owner, not a
    developer - it is stored on the document and shown in the dashboard verbatim.

    Raising this means the failure is PERMANENT: the pipeline marks the document
    failed and does not retry. Transient problems must raise something else.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
