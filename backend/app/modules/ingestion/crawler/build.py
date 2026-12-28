"""Phase 2: turn fetched pages into indexed documents.

Everything here needs the WHOLE site, which is why it is a separate phase:

* Site-wide boilerplate. Every extractor leaves some chrome behind - a cookie
  notice, "Call us now on 98765 43210", a footer address. On one page that is
  noise; across forty pages it is forty near-identical chunks that match every
  query and crowd out the real answer. A block appearing on more than half the
  pages is not content, and that can only be known after the last page.
* Duplicates. The same page is often reachable at several URLs. Keeping both
  wastes the page budget and makes the bot cite an arbitrary one of them.
* Near-duplicates. Template-heavy sites produce pages that differ only in a name
  or a date. MinHash catches those; an exact hash cannot.

Only then is each surviving page chunked and embedded with the EXISTING chunker
and embedder - a page with an unchanged content hash is skipped entirely, which
is what makes a recrawl cheap.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import structlog
from datasketch import MinHash
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.tenancy import SessionFactory, tenant_session
from app.modules.ingestion.chunking import ChunkingConfig, chunk_blocks
from app.modules.ingestion.crawler.crawl import PageRecord
from app.modules.ingestion.embedding import Embedder
from app.modules.ingestion.models import Chunk as ChunkRow
from app.modules.ingestion.models import Document, KnowledgeBase
from app.modules.ingestion.types import Block

logger = structlog.get_logger(__name__)

# Boilerplate detection needs enough pages for "more than half" to mean anything.
MIN_PAGES_FOR_BOILERPLATE = 5
BOILERPLATE_RATIO = 0.5
# A block this long is an article, not a footer, however often it repeats.
MAX_BOILERPLATE_WORDS = 60

# Fewer words than this after cleaning is not worth a chunk.
MIN_PAGE_WORDS = 50

# MinHash settings. 0.9 Jaccard is "the same page with a different name in it".
#
# 256 permutations rather than the usual 128: the standard error of a MinHash
# estimate is about 1/sqrt(permutations), so at 128 it is ~9% - measured here as
# an estimate of 0.79 for a pair whose true Jaccard is 0.87. Against a 0.9
# threshold that much noise decides real cases by luck. 256 halves it, for a
# signature that is still only 2 KB per page.
MINHASH_PERMUTATIONS = 256
NEAR_DUPLICATE_THRESHOLD = 0.9
_SHINGLE_SIZE = 5


@dataclass
class BuildStats:
    documents_indexed: int = 0
    documents_unchanged: int = 0
    duplicates: int = 0
    chunks: int = 0
    embedded_tokens: int = 0
    boilerplate_blocks_removed: int = 0
    skipped_by_reason: dict[str, int] = field(default_factory=dict)
    build_ms: int = 0
    embed_ms: int = 0


def _normalise_for_comparison(text: str) -> str:
    return " ".join(text.lower().split())


def find_boilerplate(pages: list[PageRecord]) -> set[str]:
    """Normalised block texts that appear on more than half the fetched pages."""
    fetched = [page for page in pages if page.status == "fetched"]
    if len(fetched) < MIN_PAGES_FOR_BOILERPLATE:
        return set()

    counts: Counter[str] = Counter()
    for page in fetched:
        # A set per page: a block repeated three times on ONE page is not
        # site-wide boilerplate.
        unique = {_normalise_for_comparison(block.text) for block in page.blocks}
        counts.update(unique)

    threshold = len(fetched) * BOILERPLATE_RATIO
    return {
        text
        for text, count in counts.items()
        if count > threshold and len(text.split()) <= MAX_BOILERPLATE_WORDS
    }


def strip_boilerplate(blocks: list[Block], boilerplate: set[str]) -> list[Block]:
    return [block for block in blocks if _normalise_for_comparison(block.text) not in boilerplate]


def _minhash(blocks: list[Block]) -> MinHash:
    """Shingled MinHash of a page's text.

    Word shingles rather than characters: character shingles treat two pages that
    share a long template as similar even when the words differ.
    """
    signature = MinHash(num_perm=MINHASH_PERMUTATIONS)
    words = _normalise_for_comparison(" ".join(block.text for block in blocks)).split()
    if len(words) < _SHINGLE_SIZE:
        for word in words:
            signature.update(word.encode("utf-8"))
        return signature
    for index in range(len(words) - _SHINGLE_SIZE + 1):
        shingle = " ".join(words[index : index + _SHINGLE_SIZE])
        signature.update(shingle.encode("utf-8"))
    return signature


def _canonical_preference(page: PageRecord) -> tuple[int, int, str]:
    """Which of several identical pages to keep: the shortest canonical URL.

    Shortest is a good proxy for "the real one": /courses beats
    /courses?page=1 and /index.php?id=courses.
    """
    url = page.canonical_url or page.url
    return (len(url), url.count("/"), url)


def group_duplicates(
    pages: list[PageRecord],
) -> tuple[list[PageRecord], dict[str, list[str]], int]:
    """Collapses exact and near duplicates.

    Returns the pages to keep, a map of kept URL -> alias URLs, and how many were
    collapsed. Exact matches are grouped by content hash; the survivors are then
    compared pairwise by MinHash.
    """
    fetched = [page for page in pages if page.status == "fetched"]

    by_hash: defaultdict[str, list[PageRecord]] = defaultdict(list)
    for page in fetched:
        by_hash[page.content_hash or page.url].append(page)

    keepers: list[PageRecord] = []
    aliases: dict[str, list[str]] = {}
    collapsed = 0

    for group in by_hash.values():
        group.sort(key=_canonical_preference)
        winner, *rest = group
        keepers.append(winner)
        if rest:
            aliases[winner.url] = [page.url for page in rest]
            collapsed += len(rest)
            for page in rest:
                page.status = "duplicate"
                page.reason = f"duplicate_of:{winner.url}"

    # Near-duplicates among what survived.
    signatures = [(page, _minhash(page.blocks)) for page in keepers]
    survivors: list[PageRecord] = []
    for page, signature in signatures:
        match = None
        for kept, kept_signature in [(p, s) for p, s in signatures if p in survivors]:
            if signature.jaccard(kept_signature) >= NEAR_DUPLICATE_THRESHOLD:
                match = kept
                break
        if match is None:
            survivors.append(page)
            continue
        aliases.setdefault(match.url, []).append(page.url)
        collapsed += 1
        page.status = "duplicate"
        page.reason = f"near_duplicate_of:{match.url}"

    return survivors, aliases, collapsed


async def build_documents(
    session_factory: SessionFactory,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    source_id: UUID,
    pages: list[PageRecord],
    embedder: Embedder,
    is_cancelled: Any = None,
) -> BuildStats:
    """Cleans, deduplicates and indexes every fetched page.

    Takes a session FACTORY, not a session, because it owns its own transaction
    boundaries: ONE PER PAGE. A 200-page site would otherwise hold a single
    transaction open for minutes, and a failure on page 199 would throw away 198
    pages of work.

    (Being handed an already-open tenant_session is how this was first written.
    Committing inside the `begin()` block somebody else opened fails with "Can't
    operate on closed transaction inside context manager" - the transaction
    belongs to whoever opened it, so a function that needs several must make its
    own.)
    """
    stats = BuildStats()
    started = time.monotonic()

    async with tenant_session(tenant_id, session_factory=session_factory) as session:
        knowledge_base = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        )
        chunk_config = ChunkingConfig.from_pipeline_config(
            dict(knowledge_base.pipeline_config or {}) if knowledge_base else {}
        )
        index_version = knowledge_base.active_index_version if knowledge_base else 1

    boilerplate = find_boilerplate(pages)
    if boilerplate:
        logger.info("crawl_boilerplate_found", blocks=len(boilerplate))

    for page in pages:
        if page.status != "fetched":
            continue
        original = len(page.blocks)
        page.blocks = strip_boilerplate(page.blocks, boilerplate)
        stats.boilerplate_blocks_removed += original - len(page.blocks)
        page.word_count = sum(len(block.text.split()) for block in page.blocks)

    # Thin pages are dropped BEFORE deduplication: two empty pages are not an
    # interesting duplicate pair, they are two empty pages.
    for page in pages:
        if page.status == "fetched" and page.word_count < MIN_PAGE_WORDS:
            page.status = "skipped"
            page.reason = "thin_content"

    survivors, aliases, collapsed = group_duplicates(pages)
    stats.duplicates = collapsed

    for page in survivors:
        if is_cancelled is not None and await is_cancelled():
            logger.info("build_cancelled", indexed=stats.documents_indexed)
            break

        async with tenant_session(tenant_id, session_factory=session_factory) as session:
            document, changed = await _upsert_document(
                session,
                tenant_id=tenant_id,
                kb_id=kb_id,
                source_id=source_id,
                page=page,
                aliases=aliases.get(page.url, []),
                index_version=index_version,
            )
            document_id = document.id
        page.document_id = document_id

        if not changed:
            # The content hash matches what is already indexed, so there is
            # nothing to re-chunk or re-embed. This is what makes a recrawl cheap.
            stats.documents_unchanged += 1
            page.status = "indexed"
            continue

        chunks = chunk_blocks(page.blocks, chunk_config)
        if not chunks:
            page.status = "skipped"
            page.reason = "thin_content"
            continue

        # Embedding happens OUTSIDE a transaction: it is a network call measured in
        # seconds, and holding a database connection across it would pin one
        # connection per crawl for no reason.
        embed_started = time.monotonic()
        texts = [
            chunk.embedding_text(
                document_title=page.title, contextual_header=chunk_config.contextual_header
            )
            for chunk in chunks
        ]
        vectors = embedder.embed_documents(texts)
        stats.embed_ms += int((time.monotonic() - embed_started) * 1000)

        async with tenant_session(tenant_id, session_factory=session_factory) as session:
            # Replace this document's chunks atomically, exactly as the file
            # pipeline does: a reader sees the old set or the new set, never both.
            await session.execute(
                delete(ChunkRow).where(
                    ChunkRow.document_id == document_id,
                    ChunkRow.index_version == index_version,
                )
            )
            session.add_all(
                [
                    ChunkRow(
                        tenant_id=tenant_id,
                        kb_id=kb_id,
                        document_id=document_id,
                        ordinal=chunk.ordinal,
                        heading_path=chunk.heading_path,
                        text=chunk.text,
                        token_count=chunk.token_count,
                        embedding=vector,
                        metadata_={
                            "page_start": chunk.page_start,
                            "page_end": chunk.page_end,
                            "block_types": chunk.block_types,
                            "source_type": "website",
                            "url": page.canonical_url or page.url,
                            "embedding_model": embedder.model_name,
                        },
                        flags=[],
                        index_version=index_version,
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]
            )
            await session.execute(
                update(Document).where(Document.id == document_id).values(status="indexed")
            )

        page.status = "indexed"
        stats.documents_indexed += 1
        stats.chunks += len(chunks)
        stats.embedded_tokens += sum(chunk.token_count for chunk in chunks)

    stats.skipped_by_reason = dict(
        Counter(page.reason or "unknown" for page in pages if page.status == "skipped")
    )
    stats.build_ms = int((time.monotonic() - started) * 1000)
    return stats


async def _upsert_document(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    source_id: UUID,
    page: PageRecord,
    aliases: list[str],
    index_version: int,
) -> tuple[Document, bool]:
    """Finds or creates the document for this URL. Returns (document, changed).

    `changed` False means the content hash is identical to what is already
    indexed, so there is nothing to re-chunk or re-embed - the whole point of
    storing the hash.
    """
    canonical = page.canonical_url or page.url

    document = await session.scalar(
        select(Document).where(
            Document.source_id == source_id,
            Document.canonical_url == canonical,
            Document.deleted_at.is_(None),
        )
    )

    metadata: dict[str, Any] = {
        "kind": "html",
        "url": page.url,
        "etag": page.etag,
        "last_modified": page.last_modified,
        "sitemap_lastmod": page.sitemap_lastmod,
        "aliases": aliases,
        "fetch_method": page.fetch_method,
        "word_count": page.word_count,
        "index_version": index_version,
    }

    if document is None:
        document = Document(
            tenant_id=tenant_id,
            kb_id=kb_id,
            source_id=source_id,
            url=page.url,
            canonical_url=canonical,
            filename=None,
            title=page.title,
            content_hash=page.content_hash,
            metadata_=metadata,
            status="pending",
            version=1,
        )
        session.add(document)
        await session.flush()
        return document, True

    # "Unchanged" means the content hash matches AND this index_version already
    # holds chunks for it. The second half is load-bearing: a deliberate
    # re-index bumps active_index_version and rebuilds, and the page content has
    # not changed - so hash-only logic skipped every page and produced a corpus
    # containing the uploaded files and none of the website. A silently
    # incomplete re-index is worse than a slow one, because every metric measured
    # afterwards is measured against a corpus nobody meant to build.
    already_indexed = bool(
        await session.scalar(
            select(func.count(ChunkRow.id)).where(
                ChunkRow.document_id == document.id,
                ChunkRow.index_version == index_version,
            )
        )
    )
    unchanged = (
        document.content_hash == page.content_hash
        and document.status == "indexed"
        and already_indexed
    )
    document.title = page.title
    document.url = page.url
    document.content_hash = page.content_hash
    document.metadata_ = metadata
    if unchanged:
        await session.flush()
        return document, False

    document.status = "pending"
    await session.flush()
    return document, True
