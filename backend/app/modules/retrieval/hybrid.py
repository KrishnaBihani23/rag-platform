"""Hybrid retrieval: dense + keyword, fused with Reciprocal Rank Fusion.

Neither half is sufficient on its own, and the failure modes are opposite.

Dense retrieval finds paraphrases - "how long is the data science course?"
matches "duration: eight months" with no shared words - but it is bad at exact
tokens. Ask for "45000" and a 1536-dimension embedding of a bare number is close
to nothing in particular, so the chunk containing the fee may not surface at all.

Keyword search is the mirror image: `websearch_to_tsquery` finds "45000"
immediately and is useless for the paraphrase.

RRF fuses them without needing the two score scales to be comparable, which is
the whole point: a cosine distance and a ts_rank_cd cannot be added or averaged
meaningfully, but their RANKS can. Each document scores sum(1 / (k + rank)) over
the lists it appears in, with k = 60 from the original paper.

DEFENCE IN DEPTH: every query filters on tenant_id, kb_id and index_version in
the SQL itself, even though RLS already guarantees the tenant. If a future caller
ever reaches this with the wrong context set - or with none - the query returns
nothing rather than another tenant's chunks.

`d.enabled` is filtered here for the same reason rather than in application code:
a document a customer has switched off is usually one that is WRONG now - last
year's fees - and the failure mode of forgetting the filter is confidently
quoting a superseded number. Better to return nothing.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.observability.trace import RequestTrace
from app.modules.retrieval.search import apply_iterative_scan

logger = structlog.get_logger(__name__)

# Chunks flagged as containing a prompt-injection attempt are never retrieved.
# The flag is set on day 19; filtering for it now means that work needs no change
# here, and an empty flag set costs nothing.
INJECTION_FLAG = "injection_suspect"
# Chunks whose text did not survive extraction - reversed glyph order that could
# not be repaired, mojibake from a broken font encoding. They are kept in the
# library so the owner can SEE that a file came out badly, and excluded from
# retrieval so the model is never asked to answer from them. On the real case
# this was written for, two of five context slots in one answer were such text.
LOW_QUALITY_FLAG = "low_quality"
# One array, one `&&` overlap test: adding a third reason to exclude a chunk
# should not mean editing two SQL strings and hoping both were found.
EXCLUDED_FLAGS = [INJECTION_FLAG, LOW_QUALITY_FLAG]


@dataclass
class Candidate:
    """One retrieved chunk, carrying where it came from in both rankings."""

    chunk_id: UUID
    document_id: UUID
    text: str
    heading_path: str | None
    token_count: int | None
    metadata: dict[str, Any]
    title: str | None
    url: str | None
    filename: str | None
    # Rank in each list, 1-based; None when that search did not return it.
    dense_rank: int | None = None
    keyword_rank: int | None = None
    # The raw scores, kept for the debug endpoint and for message_sources.
    dense_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None

    @property
    def page_start(self) -> int | None:
        value = self.metadata.get("page_start")
        return int(value) if isinstance(value, int) else None

    @property
    def page_end(self) -> int | None:
        value = self.metadata.get("page_end")
        return int(value) if isinstance(value, int) else None


@dataclass
class RetrievalResult:
    dense: list[Candidate] = field(default_factory=list)
    keyword: list[Candidate] = field(default_factory=list)
    fused: list[Candidate] = field(default_factory=list)
    dense_ms: int = 0
    keyword_ms: int = 0
    fuse_ms: int = 0
    # True when the precise AND query matched nothing and the OR fallback ran.
    # Recorded because it changes what the keyword arm means: an OR query ranks
    # by how many content words a chunk happens to contain, which is a weaker
    # signal than an AND match and worth knowing about when reading an eval.
    keyword_fallback_used: bool = False
    # True when the hits came from ANDing the query's SPECIFIC terms - content
    # words with the everywhere-words ("college", "course", "student") removed.
    # Still AND semantics, so still evidence the corpus contains those exact
    # words; see the relevance gate, which rescues a low-similarity question on
    # precisely this signal.
    specific_terms_used: bool = False

    @property
    def retrieval_ms(self) -> int:
        return self.dense_ms + self.keyword_ms + self.fuse_ms


# Both queries select the same columns so one row-mapper serves both.
_SELECT_COLUMNS = """
    c.id AS chunk_id,
    c.document_id,
    c.text,
    c.heading_path,
    c.token_count,
    c.metadata AS chunk_metadata,
    d.title,
    d.canonical_url,
    d.url,
    d.filename
"""

_DENSE_SQL = text(
    f"""
    SELECT
        {_SELECT_COLUMNS},
        c.embedding <=> CAST(:query_vector AS vector) AS distance
    FROM chunks c
    JOIN documents d ON d.id = c.document_id AND d.tenant_id = c.tenant_id
    WHERE c.tenant_id = :tenant_id
      AND c.kb_id = :kb_id
      AND c.index_version = :index_version
      AND c.embedding IS NOT NULL
      AND d.deleted_at IS NULL
      AND d.enabled
      AND NOT (c.flags && CAST(:excluded_flags AS text[]))
    ORDER BY c.embedding <=> CAST(:query_vector AS vector)
    LIMIT :limit
    """
)

# Two keyword queries, and the second one matters more than it looks.
#
# websearch_to_tsquery ANDs unquoted words, so "What is the fee for Full Stack
# Java?" becomes 'what' & 'is' & 'the' & 'fee' & 'for' & 'full' & 'stack' & 'java'
# - and with the `simple` configuration, which does not drop stopwords, no chunk
# contains all of those. Measured on the demo knowledge base: that question
# matched 0 chunks while the bare token "45000" matched 3. For every
# natural-language question the keyword arm therefore contributed nothing, and
# "hybrid" retrieval was quietly dense-only.
#
# The AND form stays the primary query: it is precise, and quoted phrases and
# -exclusions are the reason to use websearch_to_tsquery at all. When it matches
# nothing, the query is retried as an OR of its CONTENT terms - stopwords removed
# first, because an OR including 'the' and 'is' matches nearly every chunk and
# ts_rank_cd then ranks a page about "Admission process" above the fee table
# (measured, before this filter existed).
_KEYWORD_SQL_TEMPLATE = """
    SELECT
        {columns},
        ts_rank_cd(c.tsv, websearch_to_tsquery('simple', :query)) AS rank
    FROM chunks c
    JOIN documents d ON d.id = c.document_id AND d.tenant_id = c.tenant_id
    WHERE c.tenant_id = :tenant_id
      AND c.kb_id = :kb_id
      AND c.index_version = :index_version
      AND d.deleted_at IS NULL
      AND d.enabled
      AND NOT (c.flags && CAST(:excluded_flags AS text[]))
      AND c.tsv @@ websearch_to_tsquery('simple', :query)
    ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('simple', :query)) DESC
    LIMIT :limit
"""

_KEYWORD_SQL = text(_KEYWORD_SQL_TEMPLATE.format(columns=_SELECT_COLUMNS))

# Small and explicit, covering the question words this product actually receives
# in English, Hindi and Hinglish. The `simple` text-search configuration has no
# stopword list of its own, which is why this exists here.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "i",
        "you",
        "we",
        "they",
        "it",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "by",
        "with",
        "from",
        "about",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "so",
        "as",
        "any",
        "some",
        "me",
        "my",
        "your",
        "our",
        "their",
        "please",
        "tell",
        "give",
        "want",
        "need",
        "know",
        "much",
        "many",
        "get",
        # Hindi / Hinglish question words, transliterated as users type them.
        "kya",
        "kyaa",
        "hai",
        "hain",
        "ho",
        "hota",
        "hoti",
        "ka",
        "ki",
        "ke",
        "mein",
        "se",
        "ko",
        "kitne",
        "kitna",
        "kitni",
        "kaise",
        "kahan",
        "kab",
        "kaun",
        "aur",
        "bhi",
        "par",
        "liye",
        "sakta",
        "sakte",
        "sakti",
        "batao",
        "bataye",
        "chahiye",
    }
)

_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def content_terms(query: str) -> list[str]:
    """The words worth searching for: stopwords out, numbers always in.

    Numbers are kept whatever their length because "45000" is precisely the kind
    of token the keyword arm exists to find.
    """
    terms = []
    for raw in _WORD_RE.findall(query.lower()):
        if raw.isdigit() or raw not in _STOPWORDS and len(raw) > 2:
            terms.append(raw)
    return _unique(terms)


def _unique(terms: list[str]) -> list[str]:
    """Deduplicated with order preserved, so a built query is deterministic."""
    seen: set[str] = set()
    unique: list[str] = []
    for term in terms:
        if term not in seen:
            seen.add(term)
            unique.append(term)
    return unique


# Words that are real content words but appear on nearly every page of an
# institute's corpus, so matching one is no evidence that the corpus answers the
# question. "Is there a hostel at the college" must be rescued on `hostel`, not on
# `college`; "what is the weather in Pune" must NOT be rescued on `pune` just
# because the address mentions Pune on every page.
_GENERIC_DOMAIN_WORDS: frozenset[str] = frozenset(
    {
        "college",
        "colleges",
        "institute",
        "institution",
        "institutions",
        "university",
        "campus",
        "school",
        "academy",
        "centre",
        "center",
        "course",
        "courses",
        "programme",
        "programmes",
        "program",
        "programs",
        "student",
        "students",
        "details",
        "detail",
        "information",
        "info",
        "kindly",
        "regarding",
        "related",
        "year",
        "years",
        "new",
        "good",
        "best",
        "also",
        "one",
        "more",
        "other",
        "such",
        "very",
        "like",
        "just",
        "now",
        "here",
        "there",
        "thing",
        "things",
        "aapka",
        "aapke",
        "aapki",
        "tumhara",
        "tumhare",
        "mera",
        "mere",
        "wala",
        "wale",
        "mahavidyalaya",
    }
)


def specific_terms(query: str) -> list[str]:
    """Content terms minus the words that appear everywhere in this domain.

    Deliberately conservative: if removing the generic words leaves nothing, the
    generic words ARE the query ("tell me about the college") and the full
    content-term list is returned rather than an empty one. An empty specific
    list would otherwise silently disable the keyword arm for exactly the vaguest
    questions, which are the ones that most need a broad match.
    """
    terms = content_terms(query)
    specific = [term for term in terms if term not in _GENERIC_DOMAIN_WORDS]
    return specific or terms


def all_terms_query(query: str) -> str:
    """The query's specific terms, ANDed, quoted for websearch_to_tsquery.

    Quoted individually so a term containing punctuation cannot change the
    query's structure. Returns "" when there is nothing specific to search for.
    """
    terms = specific_terms(query)
    if not terms:
        return ""
    return " ".join(f'"{term}"' for term in terms)


def any_term_query(query: str) -> str | None:
    """The OR form of `query`, or None when nothing meaningful is left.

    Built as a query STRING rather than by rewriting the parsed tsquery, because
    websearch_to_tsquery understands the word OR natively and that keeps one SQL
    statement for both passes.
    """
    terms = content_terms(query)
    if len(terms) < 2:
        return None
    return " OR ".join(terms)


def _candidate_from_row(row: Any) -> Candidate:
    mapping = row._mapping
    metadata = dict(mapping["chunk_metadata"] or {})
    return Candidate(
        chunk_id=mapping["chunk_id"],
        document_id=mapping["document_id"],
        text=mapping["text"],
        heading_path=mapping["heading_path"],
        token_count=mapping["token_count"],
        metadata=metadata,
        title=mapping["title"],
        url=mapping["canonical_url"] or mapping["url"],
        filename=mapping["filename"],
    )


async def dense_search(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    index_version: int,
    query_vector: list[float],
    limit: int,
) -> list[Candidate]:
    """Cosine nearest neighbours over chunks.embedding."""
    await apply_iterative_scan(session)
    rows = (
        await session.execute(
            _DENSE_SQL,
            {
                "tenant_id": str(tenant_id),
                "kb_id": str(kb_id),
                "index_version": index_version,
                "query_vector": str(query_vector),
                "excluded_flags": EXCLUDED_FLAGS,
                "limit": limit,
            },
        )
    ).all()

    candidates = []
    for position, row in enumerate(rows, start=1):
        candidate = _candidate_from_row(row)
        candidate.dense_rank = position
        # Stored as a similarity, not a distance: every other score here is
        # "bigger is better", and one inverted scale is a bug waiting to happen.
        candidate.dense_score = 1.0 - float(row._mapping["distance"])
        candidates.append(candidate)
    return candidates


async def keyword_search(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    index_version: int,
    query: str,
    limit: int,
) -> tuple[list[Candidate], bool, bool]:
    """Full-text search over the generated tsvector column.

    Tries the precise AND query first and falls back to OR when it finds nothing;
    see the note above _KEYWORD_SQL_TEMPLATE for why that fallback is not
    optional.

    Returns the candidates, whether the OR fallback produced them, and whether the
    specific-terms AND query did.
    """
    params = {
        "tenant_id": str(tenant_id),
        "kb_id": str(kb_id),
        "index_version": index_version,
        "query": query,
        "excluded_flags": EXCLUDED_FLAGS,
        "limit": limit,
    }

    rows = (await session.execute(_KEYWORD_SQL, params)).all()
    fallback_used = False
    specific_used = False

    if not rows:
        # Step two, between the precise AND and the broad OR: AND the query's
        # SPECIFIC terms. "Is there a hostel at the college" ANDs to nothing
        # because no chunk contains "is", but 'hostel' on its own matches the
        # hostel page exactly. Still AND semantics, so a match is still proof the
        # corpus contains every one of those words - which is what lets the
        # relevance gate treat it as a rescue.
        narrowed = all_terms_query(query)
        if narrowed and narrowed != query:
            rows = (await session.execute(_KEYWORD_SQL, {**params, "query": narrowed})).all()
            specific_used = bool(rows)

    if not rows:
        fallback = any_term_query(query)
        if fallback:
            rows = (await session.execute(_KEYWORD_SQL, {**params, "query": fallback})).all()
            fallback_used = bool(rows)

    candidates = []
    for position, row in enumerate(rows, start=1):
        candidate = _candidate_from_row(row)
        candidate.keyword_rank = position
        candidate.keyword_score = float(row._mapping["rank"])
        candidates.append(candidate)
    return candidates, fallback_used, specific_used


def reciprocal_rank_fusion(
    dense: list[Candidate], keyword: list[Candidate], k: int
) -> list[Candidate]:
    """Fuses two ranked lists into one, by rank rather than by score.

    score(d) = sum over lists containing d of 1 / (k + rank(d))

    Merged on chunk_id, so a chunk found by both searches keeps both ranks and
    both raw scores - which is what makes the debug endpoint useful and what gets
    written to message_sources.
    """
    merged: dict[UUID, Candidate] = {}

    for candidate in dense:
        merged[candidate.chunk_id] = candidate

    for candidate in keyword:
        existing = merged.get(candidate.chunk_id)
        if existing is None:
            merged[candidate.chunk_id] = candidate
            continue
        existing.keyword_rank = candidate.keyword_rank
        existing.keyword_score = candidate.keyword_score

    for candidate in merged.values():
        score = 0.0
        if candidate.dense_rank is not None:
            score += 1.0 / (k + candidate.dense_rank)
        if candidate.keyword_rank is not None:
            score += 1.0 / (k + candidate.keyword_rank)
        candidate.rrf_score = score

    # Ties broken by chunk_id so the order is deterministic across runs: two
    # chunks found at the same rank by one list only would otherwise swap
    # positions between calls and make the debug view confusing.
    return sorted(merged.values(), key=lambda c: (-c.rrf_score, str(c.chunk_id)))


async def hybrid_search(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    index_version: int,
    query: str,
    query_vector: list[float],
    trace: RequestTrace | None = None,
) -> RetrievalResult:
    """Runs both searches and fuses them.

    `trace` is our own plain dataclass, not a vendor's client, so recording the
    three stages here costs this module nothing but a list append and keeps the
    exported trace honest - the two searches have very different latencies and
    collapsing them into one "retrieval" span hides which one is slow.
    """
    settings = get_settings()
    result = RetrievalResult()
    recorder = trace or RequestTrace(name="retrieval")

    started = time.monotonic()
    with recorder.observe("retrieve_dense") as step:
        result.dense = await dense_search(
            session,
            tenant_id=tenant_id,
            kb_id=kb_id,
            index_version=index_version,
            query_vector=query_vector,
            limit=settings.retrieval_dense_k,
        )
        result.dense_ms = int((time.monotonic() - started) * 1000)
        step.set(limit=settings.retrieval_dense_k, returned=len(result.dense))

    started = time.monotonic()
    with recorder.observe("retrieve_keyword") as step:
        (
            result.keyword,
            result.keyword_fallback_used,
            result.specific_terms_used,
        ) = await keyword_search(
            session,
            tenant_id=tenant_id,
            kb_id=kb_id,
            index_version=index_version,
            query=query,
            limit=settings.retrieval_keyword_k,
        )
        result.keyword_ms = int((time.monotonic() - started) * 1000)
        step.set(
            limit=settings.retrieval_keyword_k,
            returned=len(result.keyword),
            fallback_used=result.keyword_fallback_used,
            specific_terms_used=result.specific_terms_used,
        )

    started = time.monotonic()
    with recorder.observe("fuse") as step:
        # Fused over COPIES, so the per-list results keep their own identity for
        # the debug endpoint - reciprocal_rank_fusion mutates what it merges.
        import copy

        result.fused = reciprocal_rank_fusion(
            copy.deepcopy(result.dense), copy.deepcopy(result.keyword), settings.rrf_k
        )
        result.fuse_ms = int((time.monotonic() - started) * 1000)
        step.set(
            rrf_k=settings.rrf_k,
            fused=len(result.fused),
            overlap=sum(
                1 for c in result.fused if c.dense_rank is not None and c.keyword_rank is not None
            ),
        )

    logger.info(
        "retrieval_done",
        tenant_id=str(tenant_id),
        kb_id=str(kb_id),
        dense=len(result.dense),
        keyword=len(result.keyword),
        fused=len(result.fused),
        dense_ms=result.dense_ms,
        keyword_ms=result.keyword_ms,
        keyword_fallback_used=result.keyword_fallback_used,
    )
    return result
