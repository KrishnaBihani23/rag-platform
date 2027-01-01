"""Turning fetched pages into indexed documents, a batch at a time.

`IncrementalBuilder` is the entry point a crawl uses: it is handed each batch of
fetched pages as the crawl produces them and indexes that batch immediately, so
a page becomes searchable while the crawl is still running. `build_documents`
remains for callers that have all the pages already (the "Add a page" endpoint,
a recrawl of a handful of URLs).

Three things here genuinely need statistics over the whole site, and the
incremental design works around each rather than waiting for the last page:

* Site-wide boilerplate. Every extractor leaves some chrome behind - a cookie
  notice, "Call us now on 98765 43210", a footer address. On one page that is
  noise; across forty pages it is forty near-identical chunks that match every
  query and crowd out the real answer. Handled by computing a fingerprint from
  the first `crawl_boilerplate_sample_pages` pages, applying it to every later
  batch, and running ONE final pass with the complete statistics that re-chunks
  only the pages whose cleaned text actually changed.
  Footers that carry a fact - an address, a phone number, office timings - are
  not discarded but moved into one synthetic per-source document, so the thing a
  student most often asks for survives being repeated on every page. See
  contact_facts.
* Duplicates. The same page is often reachable at several URLs. Keeping both
  wastes the page budget and makes the bot cite an arbitrary one of them.
  Handled by checking each page's content hash against the hashes already
  indexed for this source, at insert time.
* Near-duplicates. Template-heavy sites produce pages that differ only in a name
  or a date. MinHash catches those; an exact hash cannot. Handled by an
  incremental MinHashLSH index, which is also what makes this O(n) rather than
  the O(n^2) pairwise comparison the batch version did.

Each surviving page is then chunked and embedded with the EXISTING chunker and
embedder - a page with an unchanged content hash is skipped entirely, which is
what makes a recrawl cheap.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import structlog
from datasketch import MinHash, MinHashLSH
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.tenancy import SessionFactory, tenant_session
from app.modules.ingestion.chunking import ChunkingConfig, chunk_blocks, chunk_flags
from app.modules.ingestion.crawler.contact_facts import is_worth_keeping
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

# The LSH index is a CANDIDATE GENERATOR, not the decision. Its banding makes
# detection probabilistic near its own threshold - a pair whose true Jaccard is
# exactly 0.9 is found only about half the time - so querying it at 0.9 and
# believing the answer turns "is this a duplicate?" into a coin toss, which is
# exactly what it looked like: the near-duplicate of the fee page was collapsed on
# some runs and not others. It is therefore queried at a deliberately loose
# threshold and every candidate it returns is confirmed with an exact Jaccard
# estimate against the stored signature. Recall from the index, precision from the
# comparison, and still one lookup instead of one comparison per indexed page.
LSH_CANDIDATE_THRESHOLD = 0.6


# The title of the synthetic document that holds the site's repeated facts.
SITE_INFO_TITLE = "Site-wide information (contact, address)"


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
    # Pages whose cleaned text changed once the full-site boilerplate statistics
    # were known, and which were therefore re-chunked at the end. Reported
    # because it is the cost of building incrementally, and it should be small.
    rebuilt_after_final_pass: int = 0
    site_info_blocks: int = 0


def _normalise_for_comparison(text: str) -> str:
    return " ".join(text.lower().split())


def block_counts(pages: list[PageRecord]) -> Counter[str]:
    """How many FETCHED pages each normalised block text appears on.

    A set per page: a block repeated three times on ONE page is not site-wide
    boilerplate, it is a page that repeats itself.
    """
    counts: Counter[str] = Counter()
    for page in pages:
        if page.status not in {"fetched", "indexed"}:
            continue
        counts.update({_normalise_for_comparison(block.text) for block in page.blocks})
    return counts


def boilerplate_from_counts(counts: Counter[str], pages_seen: int) -> set[str]:
    """Block texts that appear on more than half of `pages_seen` pages."""
    if pages_seen < MIN_PAGES_FOR_BOILERPLATE:
        return set()
    threshold = pages_seen * BOILERPLATE_RATIO
    return {
        text
        for text, count in counts.items()
        if count > threshold and len(text.split()) <= MAX_BOILERPLATE_WORDS
    }


def find_boilerplate(pages: list[PageRecord]) -> set[str]:
    """Normalised block texts that appear on more than half the fetched pages."""
    fetched = [page for page in pages if page.status in {"fetched", "indexed"}]
    return boilerplate_from_counts(block_counts(fetched), len(fetched))


def split_boilerplate(
    boilerplate: set[str], block_lists: Iterable[list[Block]]
) -> tuple[set[str], list[str]]:
    """Splits boilerplate into "drop it" and "keep it once".

    The second list is returned in the ORIGINAL casing of the first page it was
    seen on, because the thing being preserved is a human-readable address, and
    `normalise_for_comparison` lowercases. "Dhankawadi, Pune 411043" must not be
    indexed as "dhankawadi, pune 411043".

    Takes block LISTS rather than pages, and the caller passes the untouched
    extraction. Passing the PageRecords was a real bug: `_index_one` replaces
    `page.blocks` with the stripped version in place, so by the time the next
    batch recomputed the fingerprint the original text of the footer no longer
    existed anywhere and every site-wide fact was silently lost.
    """
    if not boilerplate:
        return set(), []

    original_by_normalised: dict[str, str] = {}
    for blocks in block_lists:
        for block in blocks:
            key = _normalise_for_comparison(block.text)
            if key in boilerplate and key not in original_by_normalised:
                original_by_normalised[key] = block.text.strip()

    keep: list[str] = []
    drop: set[str] = set()
    for key in sorted(boilerplate):
        original = original_by_normalised.get(key, key)
        if is_worth_keeping(original):
            keep.append(original)
        drop.add(key)
    return drop, keep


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


class IncrementalBuilder:
    """Indexes a crawl's pages batch by batch, while the crawl is still running.

    Created once per crawl, handed each batch as it is fetched, and finalised at
    the end. Holds the state that used to be derived from "all the pages at
    once": the boilerplate fingerprint, the near-duplicate index, and the content
    hashes already in the corpus.

    MEMORY. The extracted blocks of every page indexed so far are kept, because
    the final pass has to re-clean them against the complete boilerplate
    statistics and refetching is not an option. That is the same working set the
    two-phase version held, so nothing got worse; at a few hundred pages of plain
    text it is single-digit megabytes.
    """

    def __init__(
        self,
        session_factory: SessionFactory,
        *,
        tenant_id: UUID,
        kb_id: UUID,
        source_id: UUID,
        embedder: Embedder,
        start_url: str | None = None,
        is_cancelled: Any = None,
        settings: Settings | None = None,
    ) -> None:
        self._factory = session_factory
        self._tenant_id = tenant_id
        self._kb_id = kb_id
        self._source_id = source_id
        self._embedder = embedder
        self._start_url = start_url
        self._is_cancelled = is_cancelled
        self._config = settings or get_settings()

        self.stats = BuildStats()
        self._started = time.monotonic()
        self._prepared = False
        self._chunk_config: ChunkingConfig | None = None
        self._index_version = 1

        # Boilerplate state.
        self._counts: Counter[str] = Counter()
        self._pages_seen = 0
        self._boilerplate: set[str] = set()
        self._site_facts: list[str] = []
        # Contact lines harvested from raw HTML, counted across pages. Separate
        # from the block counts because these never reach `blocks` at all: the
        # article extractor removes footers, which is what it is for.
        self._contact_counts: Counter[str] = Counter()

        # Duplicate state.
        self._lsh = MinHashLSH(threshold=LSH_CANDIDATE_THRESHOLD, num_perm=MINHASH_PERMUTATIONS)
        self._signatures: dict[str, MinHash] = {}
        self._hash_to_url: dict[str, str] = {}

        # What was indexed, and the text it was indexed FROM, for the final pass.
        self._indexed: dict[str, PageRecord] = {}
        self._original: dict[str, list[Block]] = {}
        self._cleaned: dict[str, str] = {}

    # --- lifecycle ------------------------------------------------------

    async def prepare(self) -> None:
        """Loads the chunking configuration and what this source already holds."""
        if self._prepared:
            return
        async with tenant_session(self._tenant_id, session_factory=self._factory) as session:
            knowledge_base = await session.scalar(
                select(KnowledgeBase).where(KnowledgeBase.id == self._kb_id)
            )
            self._chunk_config = ChunkingConfig.from_pipeline_config(
                dict(knowledge_base.pipeline_config or {}) if knowledge_base else {}
            )
            self._index_version = knowledge_base.active_index_version if knowledge_base else 1

            # Hashes this source already has, so a second crawl does not index a
            # page it already holds under a different URL. Scoped to this source:
            # two sources legitimately hold the same page.
            rows = await session.execute(
                select(Document.content_hash, Document.canonical_url).where(
                    Document.source_id == self._source_id,
                    Document.deleted_at.is_(None),
                    Document.content_hash.is_not(None),
                )
            )
            for content_hash, canonical_url in rows:
                self._hash_to_url.setdefault(str(content_hash), str(canonical_url))
        self._prepared = True

    @property
    def chunk_config(self) -> ChunkingConfig:
        if self._chunk_config is None:  # pragma: no cover - prepare() is always first
            raise RuntimeError("prepare() must run before the first batch")
        return self._chunk_config

    async def add_batch(self, pages: list[PageRecord]) -> None:
        """Cleans, deduplicates and indexes one batch of fetched pages."""
        await self.prepare()
        fetched = [page for page in pages if page.status == "fetched"]
        if not fetched:
            return

        self._counts.update(block_counts(fetched))
        self._pages_seen += len(fetched)
        for page in fetched:
            self._original[page.url] = list(page.blocks)
            # A set per page: a footer repeated three times on ONE page is one
            # page's footer, not a site-wide fact.
            self._contact_counts.update(set(page.contact_lines))

        # Refined on every batch until there is a sample worth trusting
        # (`crawl_boilerplate_sample_pages`), then frozen until the final pass.
        # Below MIN_PAGES_FOR_BOILERPLATE it returns nothing at all, so the very
        # first pages are indexed with their boilerplate intact and the final pass
        # removes it - which is the right way round: a page indexed with a footer
        # is findable, and a page held back until the statistics are ready is not.
        if self._pages_seen <= self._config.crawl_boilerplate_sample_pages:
            self._compute_fingerprint()

        for page in fetched:
            if self._is_cancelled is not None and await self._is_cancelled():
                logger.info("build_cancelled", indexed=self.stats.documents_indexed)
                return
            await self._index_one(page)

    async def finalise(self) -> BuildStats:
        """Indexes anything held back, re-checks boilerplate, writes site facts."""
        await self.prepare()
        await self._final_boilerplate_pass()
        await self._write_site_information()

        self.stats.build_ms = int((time.monotonic() - self._started) * 1000)
        return self.stats

    # --- boilerplate -----------------------------------------------------

    def _compute_fingerprint(self) -> None:
        raw = boilerplate_from_counts(self._counts, self._pages_seen)
        previous = self._boilerplate
        self._boilerplate, facts = split_boilerplate(raw, self._original.values())
        for fact in facts:
            if fact not in self._site_facts:
                self._site_facts.append(fact)
        if self._boilerplate and self._boilerplate != previous:
            logger.info(
                "crawl_boilerplate_found",
                blocks=len(self._boilerplate),
                kept_as_facts=len(self._site_facts),
                sampled_pages=self._pages_seen,
            )

    async def _final_boilerplate_pass(self) -> None:
        """Re-cleans every indexed page against the COMPLETE statistics.

        The fingerprint was computed from the first fifteen pages. A block that
        appears on pages 20-60 and nowhere earlier is boilerplate too, and the
        early pages were chunked without knowing that. Only the pages whose
        cleaned text actually changed are re-chunked - on a templated site that is
        usually none of them, and re-embedding the whole corpus to find that out
        would cost more than the crawl.
        """
        full, facts = split_boilerplate(
            boilerplate_from_counts(self._counts, self._pages_seen),
            self._original.values(),
        )
        for fact in facts:
            if fact not in self._site_facts:
                self._site_facts.append(fact)
        if full == self._boilerplate:
            return
        self._boilerplate = full

        for url, page in list(self._indexed.items()):
            if self._is_cancelled is not None and await self._is_cancelled():
                return
            blocks = strip_boilerplate(self._original.get(url, []), full)
            signature = _content_signature(blocks)
            if signature == self._cleaned.get(url):
                continue
            page.blocks = blocks
            page.word_count = sum(len(block.text.split()) for block in blocks)
            if page.word_count < MIN_PAGE_WORDS:
                # It became thin once the rest of the site was known. Leave what
                # is indexed alone rather than emptying a document the owner can
                # see: a page that is 90% template is still a page, and removing
                # it here would make "in your chatbot" go DOWN at the end of a
                # crawl for no reason the owner can see.
                continue
            if await self._chunk_and_store(page):
                self._cleaned[url] = signature
                self.stats.rebuilt_after_final_pass += 1

    async def _write_site_information(self) -> None:
        """One synthetic document holding the facts the footer repeated.

        Indexed exactly once, under the start URL, so "where is the college"
        matches it and cites a page the owner recognises.
        """
        facts = list(self._site_facts)
        # A contact line on more than half the pages is the site's own footer. One
        # that appears on a single page belongs to that page and is left there.
        threshold = max(1.0, self._pages_seen * BOILERPLATE_RATIO)
        for line, count in self._contact_counts.most_common():
            if count > threshold and line not in facts:
                facts.append(line)

        if not facts or not self._start_url:
            return
        blocks = [Block(type="paragraph", text=fact) for fact in facts]
        page = PageRecord(
            url=self._start_url,
            depth=0,
            status="fetched",
            canonical_url=f"{self._start_url}#site-information",
            title=SITE_INFO_TITLE,
            content_hash=_content_signature(blocks),
            blocks=blocks,
            word_count=sum(len(fact.split()) for fact in facts),
        )
        async with tenant_session(self._tenant_id, session_factory=self._factory) as session:
            document, changed = await _upsert_document(
                session,
                tenant_id=self._tenant_id,
                kb_id=self._kb_id,
                source_id=self._source_id,
                page=page,
                aliases=[],
                index_version=self._index_version,
                kind="site_information",
            )
            page.document_id = document.id
        self.stats.site_info_blocks = len(blocks)
        if changed:
            await self._chunk_and_store(page)

    # --- indexing --------------------------------------------------------

    async def _index_one(self, page: PageRecord) -> None:
        original = len(page.blocks)
        page.blocks = strip_boilerplate(
            self._original.get(page.url, page.blocks), self._boilerplate
        )
        self.stats.boilerplate_blocks_removed += original - len(page.blocks)
        page.word_count = sum(len(block.text.split()) for block in page.blocks)

        if page.word_count < MIN_PAGE_WORDS:
            page.status = "skipped"
            page.reason = "thin_content"
            return

        # Exact duplicate of something already indexed for this source.
        content_hash = _content_signature(page.blocks)
        page.content_hash = content_hash
        existing = self._hash_to_url.get(content_hash)
        if existing is not None and existing not in {page.url, page.canonical_url}:
            page.status = "duplicate"
            page.reason = f"duplicate_of:{existing}"
            self.stats.duplicates += 1
            await self._record_alias(existing, page.url)
            return

        # Near-duplicate, via an index rather than a pairwise sweep: the batch
        # version compared every survivor against every other survivor, which is
        # 125,000 Jaccard estimates on a 500-page site and also cannot work at
        # all when the pages arrive a batch at a time.
        signature = _minhash(page.blocks)
        matches = [
            key
            for key in self._lsh.query(signature)
            if key != page.url
            and signature.jaccard(self._signatures[key]) >= NEAR_DUPLICATE_THRESHOLD
        ]
        if matches:
            page.status = "duplicate"
            page.reason = f"near_duplicate_of:{matches[0]}"
            self.stats.duplicates += 1
            await self._record_alias(matches[0], page.url)
            return

        async with tenant_session(self._tenant_id, session_factory=self._factory) as session:
            document, changed = await _upsert_document(
                session,
                tenant_id=self._tenant_id,
                kb_id=self._kb_id,
                source_id=self._source_id,
                page=page,
                aliases=[],
                index_version=self._index_version,
            )
            page.document_id = document.id

        if page.url not in self._lsh:
            self._lsh.insert(page.url, signature)
            self._signatures[page.url] = signature
        self._hash_to_url.setdefault(content_hash, page.canonical_url or page.url)
        self._indexed[page.url] = page
        self._cleaned[page.url] = content_hash

        if not changed:
            # The content hash matches what is already indexed, so there is
            # nothing to re-chunk or re-embed. This is what makes a recrawl cheap.
            self.stats.documents_unchanged += 1
            page.status = "indexed"
            return

        if await self._chunk_and_store(page):
            self.stats.documents_indexed += 1
            page.status = "indexed"
        else:
            page.status = "skipped"
            page.reason = "thin_content"

    async def _record_alias(self, winner_url: str, alias_url: str) -> None:
        """Notes on the kept document which other URL served the same page.

        A visitor who followed /fees-copy and a citation that says /fees are the
        same page; without this, an owner checking a citation against their own
        analytics finds a URL that was never cited.
        """
        winner = self._indexed.get(winner_url)
        document_id = winner.document_id if winner else None
        async with tenant_session(self._tenant_id, session_factory=self._factory) as session:
            if document_id is None:
                document_id = await session.scalar(
                    select(Document.id).where(
                        Document.source_id == self._source_id,
                        Document.canonical_url == winner_url,
                        Document.deleted_at.is_(None),
                    )
                )
            if document_id is None:
                return
            document = await session.get(Document, document_id)
            if document is None:
                return
            metadata = dict(document.metadata_ or {})
            raw = metadata.get("aliases")
            aliases = [str(item) for item in raw] if isinstance(raw, list) else []
            if alias_url in aliases:
                return
            aliases.append(alias_url)
            metadata["aliases"] = aliases
            # Reassigned rather than mutated: SQLAlchemy does not track in-place
            # changes to a JSONB dict, so appending to it would never be written.
            document.metadata_ = metadata

    async def _chunk_and_store(self, page: PageRecord) -> bool:
        """Chunks, embeds and replaces this document's chunks. False if nothing to store."""
        if page.document_id is None:  # pragma: no cover - callers always upsert first
            return False
        chunks = chunk_blocks(page.blocks, self.chunk_config)
        if not chunks:
            return False

        # Embedding happens OUTSIDE a transaction: it is a network call measured
        # in seconds, and holding a database connection across it would pin one
        # connection per crawl for no reason.
        embed_started = time.monotonic()
        texts = [
            chunk.embedding_text(
                document_title=page.title,
                contextual_header=self.chunk_config.contextual_header,
            )
            for chunk in chunks
        ]
        vectors = self._embedder.embed_documents(texts)
        self.stats.embed_ms += int((time.monotonic() - embed_started) * 1000)

        async with tenant_session(self._tenant_id, session_factory=self._factory) as session:
            # Replace this document's chunks atomically, exactly as the file
            # pipeline does: a reader sees the old set or the new set, never both.
            await session.execute(
                delete(ChunkRow).where(
                    ChunkRow.document_id == page.document_id,
                    ChunkRow.index_version == self._index_version,
                )
            )
            session.add_all(
                [
                    ChunkRow(
                        tenant_id=self._tenant_id,
                        kb_id=self._kb_id,
                        document_id=page.document_id,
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
                            "embedding_model": self._embedder.model_name,
                        },
                        flags=chunk_flags(chunk.text),
                        index_version=self._index_version,
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]
            )
            await session.execute(
                update(Document).where(Document.id == page.document_id).values(status="indexed")
            )

        self.stats.chunks += len(chunks)
        self.stats.embedded_tokens += sum(chunk.token_count for chunk in chunks)
        return True


def _content_signature(blocks: list[Block]) -> str:
    """Stable hash of cleaned text, used for "did this page change" decisions."""
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block.type.encode())
        digest.update(b"\x1f")
        digest.update(block.text.encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


async def build_documents(
    session_factory: SessionFactory,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    source_id: UUID,
    pages: list[PageRecord],
    embedder: Embedder,
    is_cancelled: Any = None,
    start_url: str | None = None,
    settings: Settings | None = None,
) -> BuildStats:
    """Cleans, deduplicates and indexes a complete set of pages in one go.

    A thin wrapper over IncrementalBuilder so there is exactly ONE indexing code
    path: callers that already hold every page (the "Add a page" endpoint, a
    targeted recrawl, most tests) hand them over as a single batch.
    """
    builder = IncrementalBuilder(
        session_factory,
        tenant_id=tenant_id,
        kb_id=kb_id,
        source_id=source_id,
        embedder=embedder,
        start_url=start_url,
        is_cancelled=is_cancelled,
        settings=settings,
    )
    await builder.add_batch(pages)
    stats = await builder.finalise()
    stats.skipped_by_reason = dict(
        Counter(page.reason or "unknown" for page in pages if page.status == "skipped")
    )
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
    kind: str = "html",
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
        "kind": kind,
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
