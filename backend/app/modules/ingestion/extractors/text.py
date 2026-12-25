"""Plain text and Markdown.

Encoding is the whole problem here. An institute's files are as likely to be
Windows-1252 (saved from Notepad or exported by old software) as UTF-8, and
Indian-language content means the text may be Devanagari - where guessing wrong
does not produce mojibake but a UnicodeDecodeError, or worse, silently wrong
characters. charset-normalizer decides, with UTF-8 tried explicitly first because
it is both the common case and self-validating: a byte sequence that decodes
cleanly as UTF-8 is almost never actually something else.
"""

from __future__ import annotations

import re
from typing import BinaryIO

from charset_normalizer import from_bytes

from app.modules.ingestion.types import Block, ExtractedDocument, ExtractionError

# "## Heading" -> level 2. Only ATX headings; Setext ("===" underlines) are rare
# in exported content and ambiguous against horizontal rules.
_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*#*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+\u2022]|\d{1,2}[.)])\s+")
# A markdown table row. Also matches the |---|---| divider, which is what we want:
# a table is recognised as "every line in this group is a row".
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")


def decode_bytes(raw: bytes) -> tuple[str, str]:
    """Decodes `raw`, returning (text, encoding name)."""
    if not raw:
        raise ExtractionError("corrupt_file", "This file is empty.")

    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass

    best = from_bytes(raw).best()
    if best is None:
        raise ExtractionError(
            "unsupported_content",
            "We could not read the text in this file. Please save it as UTF-8 and "
            "upload it again.",
        )
    return str(best), best.encoding


def _split_paragraphs(text: str) -> list[str]:
    """Blank-line separated groups, which is the paragraph rule in both .txt and
    .md."""
    groups: list[list[str]] = [[]]
    for line in text.splitlines():
        if line.strip():
            groups[-1].append(line.rstrip())
        elif groups[-1]:
            groups.append([])
    return ["\n".join(group) for group in groups if group]


def _classify(group: str) -> Block:
    """A paragraph-shaped group that is really a list or a table."""
    lines = group.split("\n")
    if all(_TABLE_ROW_RE.match(line) for line in lines) and len(lines) >= 2:
        return Block(type="table", text=group)
    if _LIST_ITEM_RE.match(lines[0]):
        return Block(type="list", text=group)
    # Prose: the line breaks were the file's wrapping, not the author's.
    return Block(type="paragraph", text=" ".join(line.strip() for line in lines))


def extract_text(stream: BinaryIO, *, filename: str | None = None) -> ExtractedDocument:
    """A .txt file: paragraphs only, no heading structure to recover."""
    text, encoding = decode_bytes(stream.read())
    blocks = [_classify(group) for group in _split_paragraphs(text)]
    return ExtractedDocument(
        title=filename,
        blocks=blocks,
        metadata={"encoding": encoding, "line_count": text.count("\n") + 1},
    )


def extract_markdown(stream: BinaryIO, *, filename: str | None = None) -> ExtractedDocument:
    """A .md file: '#' lines become headings, everything else as for .txt."""
    text, encoding = decode_bytes(stream.read())

    blocks: list[Block] = []
    title: str | None = None
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        if buffer:
            body = "\n".join(buffer).strip()
            buffer.clear()
            if body:
                blocks.append(_classify(body))

    for line in text.splitlines():
        # Inside a fenced code block nothing is markdown: a '#' there is a comment
        # or a shell prompt, not a heading.
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            buffer.append(line.rstrip())
            continue
        if in_fence:
            buffer.append(line.rstrip())
            continue

        heading = _ATX_HEADING_RE.match(line.strip())
        if heading:
            flush()
            level = len(heading.group(1))
            heading_text = heading.group(2).strip()
            if title is None and level == 1:
                title = heading_text
            blocks.append(Block(type="heading", text=heading_text, level=level))
            continue

        if not line.strip():
            flush()
            continue

        buffer.append(line.rstrip())

    flush()

    return ExtractedDocument(
        title=title or filename,
        blocks=blocks,
        metadata={"encoding": encoding, "heading_count": sum(1 for b in blocks if b.level)},
    )
