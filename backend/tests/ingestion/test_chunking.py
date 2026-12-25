"""Test group 2: the chunker.

These are pure-function tests over Blocks, with no files involved - which is the
payoff of the common intermediate format. They are also the tests that matter
most for answer quality: every one of them describes a way a chatbot could quote
the wrong thing.
"""

from __future__ import annotations

from app.modules.ingestion.chunking import (
    MIN_TRAILING_CHUNK_TOKENS,
    ChunkingConfig,
    chunk_blocks,
    count_tokens,
)
from app.modules.ingestion.types import Block


def paragraph(text: str, page: int | None = None) -> Block:
    return Block(type="paragraph", text=text, page=page)


def heading(text: str, level: int) -> Block:
    return Block(type="heading", text=text, level=level)


def _sentences(count: int, marker: str = "x") -> str:
    """Prose with real sentence boundaries, so overlap has somewhere to cut."""
    return " ".join(
        f"This is sentence number {index} of the {marker} section and it carries "
        f"enough words to cost a predictable number of tokens."
        for index in range(count)
    )


# --- limits -------------------------------------------------------------------


def test_no_chunk_ever_exceeds_the_hard_maximum() -> None:
    blocks = [heading("Prospectus", 1)] + [paragraph(_sentences(12, f"p{i}")) for i in range(10)]
    config = ChunkingConfig()

    chunks = chunk_blocks(blocks, config)

    assert chunks
    for chunk in chunks:
        assert chunk.token_count <= config.max_tokens, (
            f"chunk {chunk.ordinal} is {chunk.token_count} tokens, over the "
            f"{config.max_tokens} limit"
        )
        # The recorded count must match the text, or the embedding budget is a lie.
        assert chunk.token_count == count_tokens(chunk.text)


def test_a_single_block_larger_than_the_maximum_is_split() -> None:
    blocks = [heading("Long", 1), paragraph(_sentences(120))]
    config = ChunkingConfig()

    chunks = chunk_blocks(blocks, config)

    assert len(chunks) > 1
    assert all(chunk.token_count <= config.max_tokens for chunk in chunks)


# --- heading paths ----------------------------------------------------------------


def test_heading_path_nests_and_resets_at_the_right_level() -> None:
    blocks = [
        heading("Courses", 1),
        heading("Full Stack Java", 2),
        heading("Fees", 3),
        paragraph("The fee is 45000 rupees."),
        # A level-2 heading must drop BOTH the old level 2 and the level 3 under it.
        heading("Data Science", 2),
        paragraph("The fee is 55000 rupees."),
    ]

    chunks = chunk_blocks(blocks)
    paths = {chunk.heading_path for chunk in chunks}

    assert "Courses > Full Stack Java > Fees" in paths
    assert "Courses > Data Science" in paths
    assert "Courses > Full Stack Java > Fees > Data Science" not in paths


def test_content_before_the_first_heading_has_no_path() -> None:
    chunks = chunk_blocks([paragraph("A preamble with no heading above it.")])
    assert len(chunks) == 1
    assert chunks[0].heading_path is None


def test_a_chunk_never_mixes_two_sections() -> None:
    """The product reason: a fee under "Java" and a fee under "Data Science" in one
    chunk means the bot can quote the wrong price."""
    blocks = [
        heading("Full Stack Java", 1),
        paragraph("Java costs 45000 rupees."),
        heading("Data Science", 1),
        paragraph("Data Science costs 55000 rupees."),
    ]

    chunks = chunk_blocks(blocks)

    for chunk in chunks:
        has_java = "45000" in chunk.text
        has_ds = "55000" in chunk.text
        assert not (has_java and has_ds), f"two sections merged: {chunk.text!r}"


# --- overlap ------------------------------------------------------------------------


def test_overlap_carries_text_forward_inside_a_section() -> None:
    blocks = [heading("One", 1)] + [paragraph(_sentences(10, f"s{i}")) for i in range(8)]
    config = ChunkingConfig(target_tokens=200, max_tokens=300, overlap_tokens=60)

    chunks = chunk_blocks(blocks, config)
    assert len(chunks) >= 2

    # Some sentence from the end of chunk N reappears at the start of chunk N+1.
    overlaps = 0
    for previous, nxt in zip(chunks, chunks[1:], strict=False):
        if previous.heading_path != nxt.heading_path:
            continue
        tail_sentences = [s for s in previous.text.split(". ") if s.strip()][-3:]
        if any(sentence[:40] in nxt.text for sentence in tail_sentences):
            overlaps += 1
    assert overlaps > 0, "expected at least one chunk to carry its predecessor's tail"


def test_overlap_never_crosses_a_heading() -> None:
    """Overlap exists to keep a straddling sentence findable. Carried across a
    heading it would reintroduce exactly the contamination sections prevent."""
    marker = "UNIQUE-MARKER-FROM-THE-FIRST-SECTION"
    blocks = [
        heading("First", 1),
        paragraph(f"{_sentences(6, 'a')} {marker}."),
        heading("Second", 1),
        paragraph(_sentences(6, "b")),
    ]

    chunks = chunk_blocks(blocks, ChunkingConfig(target_tokens=120, max_tokens=200))

    for chunk in chunks:
        if chunk.heading_path == "Second":
            assert marker not in chunk.text, "first section's text leaked across the heading"


# --- tables -------------------------------------------------------------------------------


def _markdown_table(rows: int) -> Block:
    lines = ["| Course | Fees | Duration |", "| --- | --- | --- |"]
    lines += [f"| Course {i} | {10000 + i} | {i} months |" for i in range(rows)]
    return Block(type="table", text="\n".join(lines))


def test_a_small_table_stays_in_one_chunk() -> None:
    blocks = [heading("Fees", 1), _markdown_table(5)]
    chunks = chunk_blocks(blocks)

    table_chunks = [c for c in chunks if "table" in c.block_types]
    assert len(table_chunks) == 1
    assert "| Course 0 |" in table_chunks[0].text
    assert "| Course 4 |" in table_chunks[0].text


def test_a_big_table_splits_by_rows_and_repeats_the_header() -> None:
    config = ChunkingConfig()
    blocks = [heading("Fees", 1), _markdown_table(400)]

    chunks = chunk_blocks(blocks, config)
    table_chunks = [c for c in chunks if "table" in c.block_types]

    assert len(table_chunks) > 1, "a 400-row table must not be one chunk"
    for chunk in table_chunks:
        assert chunk.token_count <= config.max_tokens
        # Every piece restates the header, so a row group read alone still says
        # what its columns mean.
        assert chunk.text.startswith("| Course | Fees | Duration |")

    # No row is split: every data line is intact and appears exactly once.
    all_rows = [
        line
        for chunk in table_chunks
        for line in chunk.text.split("\n")
        if line.startswith("| Course ") and "Fees" not in line
    ]
    assert len(all_rows) == 400
    assert len(set(all_rows)) == 400
    for row in all_rows:
        assert row.count("|") == 4, f"row looks truncated: {row!r}"


def test_a_table_is_not_merged_with_surrounding_prose() -> None:
    blocks = [
        heading("Fees", 1),
        paragraph("Our fees are below."),
        _markdown_table(3),
        paragraph("Instalments are available."),
    ]
    chunks = chunk_blocks(blocks)

    table_chunk = next(c for c in chunks if "table" in c.block_types)
    assert table_chunk.block_types == ["table"]
    assert "Our fees are below." not in table_chunk.text


# --- trailing merge ----------------------------------------------------------------------------


def test_a_tiny_trailing_chunk_is_merged_into_the_previous_one() -> None:
    """A 10-token fragment retrieves badly alone, and its context is the chunk
    before it."""
    config = ChunkingConfig(target_tokens=120, max_tokens=600, overlap_tokens=0)
    blocks = [
        heading("Section", 1),
        paragraph(_sentences(14, "body")),
        paragraph("Thank you."),
    ]

    chunks = chunk_blocks(blocks, config)

    assert all(
        chunk.token_count >= MIN_TRAILING_CHUNK_TOKENS or len(chunks) == 1 for chunk in chunks
    ), [c.token_count for c in chunks]
    assert "Thank you." in chunks[-1].text


# --- determinism ----------------------------------------------------------------------------------


def test_chunking_is_deterministic() -> None:
    """Re-indexing an unchanged document must not churn the vector store."""
    blocks = [
        heading("Courses", 1),
        paragraph(_sentences(20, "a")),
        _markdown_table(40),
        heading("Admissions", 2),
        paragraph(_sentences(15, "b")),
    ]

    first = chunk_blocks(blocks, ChunkingConfig())
    second = chunk_blocks(blocks, ChunkingConfig())

    assert [(c.ordinal, c.text, c.heading_path, c.token_count) for c in first] == [
        (c.ordinal, c.text, c.heading_path, c.token_count) for c in second
    ]


def test_ordinals_are_contiguous_and_start_at_zero() -> None:
    blocks = [heading("A", 1), paragraph(_sentences(30, "a")), heading("B", 1), paragraph("Short.")]
    chunks = chunk_blocks(blocks)
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))


# --- page ranges and config -----------------------------------------------------------------------


def test_page_range_spans_the_blocks_in_the_chunk() -> None:
    blocks = [
        heading("Section", 1),
        paragraph("First page content.", page=3),
        paragraph("Still the same section.", page=4),
    ]
    chunks = chunk_blocks(blocks, ChunkingConfig(target_tokens=400))

    assert chunks[0].page_start == 3
    assert chunks[0].page_end == 4


def test_pipeline_config_overrides_the_defaults() -> None:
    config = ChunkingConfig.from_pipeline_config(
        {
            "chunk_target_tokens": 100,
            "chunk_max_tokens": 150,
            "chunk_overlap_tokens": 20,
            "contextual_header": False,
        }
    )
    assert (config.target_tokens, config.max_tokens, config.overlap_tokens) == (100, 150, 20)
    assert config.contextual_header is False

    chunks = chunk_blocks([heading("S", 1), paragraph(_sentences(40))], config)
    assert all(chunk.token_count <= 150 for chunk in chunks)


def test_pipeline_config_ignores_nonsense_values() -> None:
    """A typo in one knowledge base's config must not stop its documents being
    indexed at all."""
    config = ChunkingConfig.from_pipeline_config(
        {"chunk_target_tokens": "not a number", "chunk_overlap_tokens": None}
    )
    assert config.target_tokens == ChunkingConfig().target_tokens
    assert config.overlap_tokens == ChunkingConfig().overlap_tokens


def test_overlap_cannot_swallow_the_whole_target() -> None:
    """Overlap at or above the target would mean chunking never advances."""
    config = ChunkingConfig.from_pipeline_config(
        {"chunk_target_tokens": 100, "chunk_overlap_tokens": 500}
    )
    assert config.overlap_tokens <= config.target_tokens // 2


def test_contextual_header_prefixes_title_and_path_only_for_embedding() -> None:
    chunks = chunk_blocks([heading("Fees", 1), paragraph("45000 rupees.")])
    chunk = chunks[0]

    embedded = chunk.embedding_text(document_title="Prospectus", contextual_header=True)
    assert embedded.startswith("Prospectus\nFees\n\n")
    assert "45000 rupees." in embedded

    # The stored text stays clean: an answer must quote the passage, not the
    # decorated form.
    assert chunk.text == "45000 rupees."
    assert chunk.heading_path == "Fees"
    assert chunk.embedding_text(document_title="Prospectus", contextual_header=False) == chunk.text
