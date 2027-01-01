"""Structure-aware chunking.

The unit of retrieval is a chunk, so the quality of every answer the product ever
gives is bounded by this file.

Three decisions shape it:

  * Chunks never cross a heading. A fee table under "Full Stack Java" and one
    under "Data Science" must never land in the same chunk, or the bot will quote
    the wrong price. Headings are what the formats agree on, so they are the
    boundary.
  * Every chunk carries its heading path ("Courses > Full Stack Java > Fees").
    Retrieval needs it to disambiguate - "45000" means nothing without it - and it
    is prepended to the embedded text when contextual_header is on.
  * Overlap is within a section only. Carrying the tail of the previous chunk
    forward keeps a sentence that straddles a boundary findable, but carrying it
    across a heading would reintroduce exactly the contamination the first rule
    prevents.

Determinism is a requirement, not an accident: the same blocks must always give
the same chunks, because re-indexing an unchanged document must not churn the
vector store. Nothing here consults a clock, a random source or a set's iteration
order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import tiktoken

from app.modules.ingestion.types import Block

# --- defaults (overridable per knowledge base via pipeline_config) -----------

DEFAULT_CHUNK_TARGET_TOKENS = 450
DEFAULT_CHUNK_MAX_TOKENS = 600
DEFAULT_CHUNK_OVERLAP_TOKENS = 60
DEFAULT_CONTEXTUAL_HEADER = True
# A chunk shorter than this at the END of a section is merged backwards: a 20-token
# fragment retrieves badly on its own and its context is the chunk before it.
MIN_TRAILING_CHUNK_TOKENS = 80

ENCODING_NAME = "cl100k_base"

_HEADING_SEPARATOR = " > "
# Sentence end: ., ! or ? followed by whitespace. Overlap is cut here rather than
# mid-sentence, since half a sentence embeds poorly.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def _encoding() -> Any:
    """The tokeniser, loaded once per process.

    tiktoken reads its BPE file from TIKTOKEN_CACHE_DIR, which the Docker build
    pre-populates - so this never reaches the network.
    """
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


@dataclass(frozen=True)
class ChunkingConfig:
    target_tokens: int = DEFAULT_CHUNK_TARGET_TOKENS
    max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    contextual_header: bool = DEFAULT_CONTEXTUAL_HEADER

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any] | None) -> ChunkingConfig:
        """Reads knowledge_bases.pipeline_config, falling back to the defaults.

        Unknown keys are ignored and a malformed value falls back rather than
        raising: a typo in one knowledge base's config must not stop its documents
        being indexed at all.
        """
        source = config or {}

        def integer(key: str, default: int) -> int:
            value = source.get(key, default)
            return value if isinstance(value, int) and not isinstance(value, bool) else default

        def boolean(key: str, default: bool) -> bool:
            value = source.get(key, default)
            return value if isinstance(value, bool) else default

        target = integer("chunk_target_tokens", DEFAULT_CHUNK_TARGET_TOKENS)
        maximum = integer("chunk_max_tokens", DEFAULT_CHUNK_MAX_TOKENS)
        # A target above the hard max is incoherent; the max wins.
        target = min(target, maximum)
        overlap = integer("chunk_overlap_tokens", DEFAULT_CHUNK_OVERLAP_TOKENS)
        # Overlap must leave room for new content, or chunking cannot advance.
        overlap = max(0, min(overlap, target // 2))

        return cls(
            target_tokens=max(1, target),
            max_tokens=max(1, maximum),
            overlap_tokens=overlap,
            contextual_header=boolean("contextual_header", DEFAULT_CONTEXTUAL_HEADER),
        )


@dataclass(frozen=True)
class Chunk:
    """One unit of retrieval, ready to embed and store."""

    ordinal: int
    text: str
    heading_path: str | None
    token_count: int
    page_start: int | None
    page_end: int | None
    block_types: list[str]

    def embedding_text(self, *, document_title: str | None, contextual_header: bool) -> str:
        """What is sent to the embedding API.

        The title and heading path are prepended so the vector reflects where the
        text sits in the document, not just the words in it. The CHUNK ROW keeps
        `text` and `heading_path` separately: an answer must quote the passage, not
        this decorated form.
        """
        if not contextual_header:
            return self.text
        prefix = "\n".join(part for part in (document_title, self.heading_path) if part)
        return f"{prefix}\n\n{self.text}" if prefix else self.text


# --- internals ---------------------------------------------------------------


@dataclass
class _Section:
    """A run of blocks under one heading path."""

    heading_path: str | None
    blocks: list[Block] = field(default_factory=list)


def _split_sections(blocks: list[Block]) -> list[_Section]:
    """Groups blocks into sections, tracking the heading hierarchy.

    A heading at level N replaces every heading at level >= N: "Courses" (1) then
    "Java" (2) then "Fees" (3) then a new "Data Science" (2) gives
    "Courses > Data Science", not "Courses > Java > Fees > Data Science".
    """
    sections: list[_Section] = []
    # Index 0 unused so that level N lives at stack[N].
    stack: list[str | None] = [None] * 7
    current: _Section | None = None

    for block in blocks:
        if block.type == "heading":
            level = block.level or 1
            stack[level] = block.text
            for deeper in range(level + 1, 7):
                stack[deeper] = None
            path = _HEADING_SEPARATOR.join(part for part in stack[1:] if part)
            current = _Section(heading_path=path or None)
            sections.append(current)
            continue

        if current is None:
            # Content before the first heading (a preamble, or a format with no
            # headings at all, like CSV).
            current = _Section(heading_path=None)
            sections.append(current)
        current.blocks.append(block)

    return [section for section in sections if section.blocks]


def _sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_END_RE.split(text)]
    return [part for part in parts if part]


def _overlap_text(text: str, overlap_tokens: int) -> str:
    """The tail of `text`, at most `overlap_tokens` long, cut at a sentence
    boundary."""
    if overlap_tokens <= 0:
        return ""
    sentences = _sentences(text)
    if not sentences:
        return ""

    kept: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        cost = count_tokens(sentence)
        if total + cost > overlap_tokens and kept:
            break
        kept.insert(0, sentence)
        total += cost
        if total >= overlap_tokens:
            break
    return " ".join(kept)


def _split_table_by_rows(block: Block, config: ChunkingConfig) -> list[Block]:
    """Splits an oversized table into row groups, repeating the header.

    Never splits inside a row: a half-row is worse than useless, since the values
    lose the columns they belong to. The header line (and the markdown divider, or
    the "Columns: ..." line a CSV block carries) is repeated at the top of every
    group so each piece reads on its own.
    """
    lines = block.text.split("\n")
    if len(lines) <= 1:
        return [block]

    # Markdown table: header + |---| divider. CSV record block: a "Columns:" line.
    header_size = (
        2 if len(lines) > 1 and set(lines[1].replace("|", "").strip()) <= set("-: ") else 1
    )
    header = lines[:header_size]
    rows = lines[header_size:]
    if not rows:
        return [block]

    header_tokens = count_tokens("\n".join(header))
    groups: list[list[str]] = [[]]
    current_tokens = header_tokens

    for row in rows:
        row_tokens = count_tokens(row)
        if groups[-1] and current_tokens + row_tokens > config.max_tokens:
            groups.append([])
            current_tokens = header_tokens
        groups[-1].append(row)
        current_tokens += row_tokens

    return [
        Block(type="table", text="\n".join(header + group), page=block.page)
        for group in groups
        if group
    ]


def _pack_section(section: _Section, config: ChunkingConfig) -> list[dict[str, Any]]:
    """Packs one section's blocks into chunk payloads (text + page range + types)."""
    # Oversized tables become several table blocks first, so packing only ever
    # sees blocks that fit.
    blocks: list[Block] = []
    for block in section.blocks:
        if block.type == "table" and count_tokens(block.text) > config.max_tokens:
            blocks.extend(_split_table_by_rows(block, config))
        else:
            blocks.append(block)

    chunks: list[dict[str, Any]] = []
    buffer: list[Block] = []
    buffer_tokens = 0
    carried: str = ""

    def flush() -> None:
        nonlocal buffer, buffer_tokens, carried
        if not buffer:
            return
        body = "\n\n".join(block.text for block in buffer)

        # The hard maximum is enforced HERE, where the final text is assembled, so
        # that no packing path above can produce an over-budget chunk by adding
        # overlap to a block that was already at the limit. Overlap is a
        # retrieval nicety; max_tokens is a contract with the embedding model, so
        # when they conflict the overlap is dropped.
        room = config.max_tokens - count_tokens(body)
        prefix = carried if carried and count_tokens(carried) <= room else ""
        text = f"{prefix}\n\n{body}" if prefix else body

        pages = [block.page for block in buffer if block.page is not None]
        chunks.append(
            {
                "text": text,
                "token_count": count_tokens(text),
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "block_types": sorted({block.type for block in buffer}),
            }
        )
        carried = _overlap_text(text, config.overlap_tokens)
        buffer = []
        buffer_tokens = 0

    for block in blocks:
        block_tokens = count_tokens(block.text)

        # A table is atomic once it fits: splitting it across chunks would strand
        # rows from their header. It also sits OUTSIDE the overlap chain - prose
        # carried into a table would corrupt the markdown, and a tail of table rows
        # carried into the next paragraph is noise, not context.
        if block.type == "table":
            if buffer:
                flush()
            carried = ""
            chunks.append(
                {
                    "text": block.text,
                    "token_count": block_tokens,
                    "page_start": block.page,
                    "page_end": block.page,
                    "block_types": ["table"],
                }
            )
            continue

        carried_tokens = count_tokens(carried) if carried else 0
        if buffer and carried_tokens + buffer_tokens + block_tokens > config.max_tokens:
            flush()
            carried_tokens = count_tokens(carried) if carried else 0

        # A single block larger than the budget is split by sentence.
        if carried_tokens + block_tokens > config.max_tokens:
            if buffer:
                flush()
                carried_tokens = count_tokens(carried) if carried else 0
            for piece in _split_long_text(block, config):
                buffer = [piece]
                buffer_tokens = count_tokens(piece.text)
                flush()
            continue

        buffer.append(block)
        buffer_tokens += block_tokens
        if carried_tokens + buffer_tokens >= config.target_tokens:
            flush()

    flush()

    # A short tail belongs with the chunk before it, not on its own - UNLESS either
    # side is a table. Appending "Thank you." to a markdown table breaks the table,
    # and prefixing a table with stray prose does the same.
    if (
        len(chunks) >= 2
        and chunks[-1]["token_count"] < MIN_TRAILING_CHUNK_TOKENS
        and chunks[-2]["token_count"] + chunks[-1]["token_count"] <= config.max_tokens
        and "table" not in chunks[-1]["block_types"]
        and "table" not in chunks[-2]["block_types"]
    ):
        tail = chunks.pop()
        previous = chunks[-1]
        previous["text"] = f"{previous['text']}\n\n{tail['text']}"
        previous["token_count"] = count_tokens(previous["text"])
        pages = [
            page
            for page in (
                previous["page_start"],
                previous["page_end"],
                tail["page_start"],
                tail["page_end"],
            )
            if page is not None
        ]
        previous["page_start"] = min(pages) if pages else None
        previous["page_end"] = max(pages) if pages else None
        previous["block_types"] = sorted(set(previous["block_types"]) | set(tail["block_types"]))

    return chunks


def _split_long_text(block: Block, config: ChunkingConfig) -> list[Block]:
    """Splits one oversized prose block at sentence boundaries.

    Pieces are sized against the full maximum; flush() drops the carried overlap
    for any piece that leaves no room for it, which keeps the budget arithmetic in
    exactly one place.
    """
    budget = config.max_tokens
    pieces: list[Block] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in _sentences(block.text) or [block.text]:
        cost = count_tokens(sentence)
        if current and current_tokens + cost > budget:
            pieces.append(Block(type=block.type, text=" ".join(current), page=block.page))
            current = []
            current_tokens = 0
        current.append(sentence)
        current_tokens += cost

    if current:
        pieces.append(Block(type=block.type, text=" ".join(current), page=block.page))
    return pieces


def chunk_blocks(blocks: list[Block], config: ChunkingConfig | None = None) -> list[Chunk]:
    """Turns extracted blocks into ordered chunks.

    Pure and deterministic: same blocks plus same config always gives the same
    chunks, byte for byte.
    """
    settings = config or ChunkingConfig()
    chunks: list[Chunk] = []

    for section in _split_sections(blocks):
        for payload in _pack_section(section, settings):
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    text=payload["text"],
                    heading_path=section.heading_path,
                    token_count=payload["token_count"],
                    page_start=payload["page_start"],
                    page_end=payload["page_end"],
                    block_types=payload["block_types"],
                )
            )

    return chunks


def chunk_flags(text: str) -> list[str]:
    """The retrieval flags a freshly-built chunk should carry.

    Currently one: `low_quality`, for text that did not survive extraction. Kept
    here rather than in either insert path so the website pipeline and the file
    pipeline cannot disagree about what counts.
    """
    from app.modules.ingestion.readability import is_low_quality
    from app.modules.retrieval.hybrid import LOW_QUALITY_FLAG

    return [LOW_QUALITY_FLAG] if is_low_quality(text) else []
