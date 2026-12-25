"""Text normalisation applied to every extracted document, whatever its format.

Four jobs, in order:

  1. NFKC - folds the compatibility characters that PDFs are full of (ligatures
     like "ﬁ", full-width punctuation, non-breaking spaces) onto their ordinary
     equivalents. Without this, "office" extracted as "oﬃce" never matches a
     user's query, and the token count is wrong too.
  2. Strip control characters - extraction artefacts that would otherwise reach
     the embedding API and the database.
  3. Collapse whitespace - runs of spaces/tabs become one space; a run of blank
     lines becomes one. Tables keep their line structure (a markdown table is
     meaningless without newlines), prose does not.
  4. Drop empty blocks - after the above, a block that held only whitespace or
     control characters has nothing left to index.
"""

from __future__ import annotations

import re
import unicodedata

from app.modules.ingestion.types import Block, ExtractedDocument

# Control (Cc) and format (Cf) characters, minus tab and newline - those carry
# meaning in markdown tables and lists. Written as explicit ranges rather than
# derived from unicodedata at import time, which would mean a category lookup for
# every one of the 1.1M code points on every process start.
#   \x00-\x08\x0b-\x1f\x7f-\x9f  Cc, keeping \t (\x09) and \n (\x0a)
#   \xad                         soft hyphen
#   \u200b-\u200f\u202a-\u202e\u2060-\u206f  zero-width and BiDi controls
#   \ufeff                       BOM / zero-width no-break space
#   \ufff9-\ufffb                interlinear annotation
_CONTROL_RE = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\xad\u200b-\u200f\u202a-\u202e\u2060-\u206f" "\ufeff\ufff9-\ufffb]"
)

_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Formats whose text is line-structured: collapsing newlines would destroy it.
_LINE_STRUCTURED = frozenset({"table", "list"})


def normalize_text(text: str, *, keep_lines: bool) -> str:
    """Normalises one block's text. `keep_lines` preserves single newlines."""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_RE.sub("", text)
    text = _HORIZONTAL_WS_RE.sub(" ", text)
    if keep_lines:
        # Trim each line, drop runs of blank lines, keep the rest.
        text = "\n".join(line.strip() for line in text.split("\n"))
        text = _BLANK_LINES_RE.sub("\n\n", text)
    else:
        text = text.replace("\n", " ")
        text = _HORIZONTAL_WS_RE.sub(" ", text)
    return text.strip()


def normalize_block(block: Block) -> Block | None:
    """Returns the normalised block, or None if nothing survived."""
    text = normalize_text(block.text, keep_lines=block.type in _LINE_STRUCTURED)
    if not text:
        return None
    return Block(type=block.type, text=text, level=block.level, page=block.page)


def normalize_document(document: ExtractedDocument) -> ExtractedDocument:
    blocks = [normalized for block in document.blocks if (normalized := normalize_block(block))]
    title = normalize_text(document.title, keep_lines=False) if document.title else None
    return ExtractedDocument(title=title or None, blocks=blocks, metadata=document.metadata)
