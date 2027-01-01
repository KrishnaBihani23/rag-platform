"""The content pipeline: a knowledge_base holds sources, which are crawled/uploaded
by ingestion_jobs into documents, which are split into chunks for retrieval.

Composite FKs (child.parent_id, child.tenant_id) -> parent(id, tenant_id) make it
impossible at the database level for a row in tenant A to point at a row in
tenant B - see the migration (0002_core_schema) for the matching UNIQUE (id,
tenant_id) constraints this depends on.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import TIMESTAMP, Computed, ForeignKey, ForeignKeyConstraint, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.core.config import EMBEDDING_DIMENSIONS
from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class KnowledgeBase(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "knowledge_bases"

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    name: Mapped[str]
    active_index_version: Mapped[int]
    pipeline_config: Mapped[dict[str, object]] = mapped_column(JSONB)


class Source(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "sources"
    __table_args__ = (
        ForeignKeyConstraint(
            ["kb_id", "tenant_id"], ["knowledge_bases.id", "knowledge_bases.tenant_id"]
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    kb_id: Mapped[uuid.UUID]
    type: Mapped[str]
    url: Mapped[str | None]
    crawl_config: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    status: Mapped[str]
    last_synced_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class IngestionJob(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        ForeignKeyConstraint(["source_id", "tenant_id"], ["sources.id", "sources.tenant_id"]),
        ForeignKeyConstraint(
            ["document_id", "tenant_id"],
            ["documents.id", "documents.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    source_id: Mapped[uuid.UUID]
    # Null for job types that cover many documents at once (a site crawl); set for
    # the single-document types (upload, reindex).
    document_id: Mapped[uuid.UUID | None]
    type: Mapped[str]
    status: Mapped[str]
    stats: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    error: Mapped[str | None]
    started_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    # Cooperative cancellation. Checked between pages and between phases, so a
    # cancelled crawl keeps whatever it had already indexed - unlike a Celery
    # revoke, which kills the process mid-write.
    #
    # default=False is load-bearing: without it SQLAlchemy sends an explicit NULL
    # for any INSERT that omits the column, and the database's own DEFAULT false
    # never applies - a NotNullViolation rather than the obvious fallback.
    cancel_requested: Mapped[bool] = mapped_column(default=False)
    # Coarse progress, written by the worker as it moves through a crawl. The
    # counters are denormalised on purpose: the dashboard polls this one row
    # every 3 s, and deriving them from crawl_pages would be three aggregate
    # scans per poll per viewer.
    stage: Mapped[str | None]
    pages_found: Mapped[int] = mapped_column(default=0)
    pages_read: Mapped[int] = mapped_column(default=0)
    pages_added: Mapped[int] = mapped_column(default=0)
    pages_target: Mapped[int | None]


class Document(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (
        ForeignKeyConstraint(
            ["kb_id", "tenant_id"], ["knowledge_bases.id", "knowledge_bases.tenant_id"]
        ),
        ForeignKeyConstraint(["source_id", "tenant_id"], ["sources.id", "sources.tenant_id"]),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    kb_id: Mapped[uuid.UUID]
    source_id: Mapped[uuid.UUID]
    url: Mapped[str | None]
    canonical_url: Mapped[str | None]
    filename: Mapped[str | None]
    title: Mapped[str | None]
    content_hash: Mapped[str | None]
    metadata_: Mapped[dict[str, object]] = mapped_column("metadata", JSONB)
    status: Mapped[str]
    version: Mapped[int]
    # The stale-content switch. False takes the document out of retrieval, out of
    # eval dataset generation and out of the "in your chatbot" count, without
    # deleting it - an institute keeps last year's fee circular, it just must not
    # be answered from. default= rather than server_default so the ORM omits the
    # column instead of sending NULL into a NOT NULL column.
    enabled: Mapped[bool] = mapped_column(default=True)
    deleted_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class Chunk(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["kb_id", "tenant_id"], ["knowledge_bases.id", "knowledge_bases.tenant_id"]
        ),
        ForeignKeyConstraint(
            ["document_id", "tenant_id"],
            ["documents.id", "documents.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    kb_id: Mapped[uuid.UUID]
    document_id: Mapped[uuid.UUID]
    ordinal: Mapped[int]
    heading_path: Mapped[str | None]
    text: Mapped[str]
    token_count: Mapped[int | None]
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
    # Generated (STORED) column - Computed() marks it server-generated so the ORM
    # never includes it in INSERT/UPDATE (Postgres rejects a value for it either way).
    tsv: Mapped[str | None] = mapped_column(
        TSVECTOR, Computed("to_tsvector('simple', coalesce(heading_path, '') || ' ' || text)")
    )
    metadata_: Mapped[dict[str, object]] = mapped_column("metadata", JSONB)
    flags: Mapped[list[str]] = mapped_column(ARRAY(Text))
    index_version: Mapped[int | None]


class CrawlPage(UUIDPKMixin, TimestampMixin, Base):
    """One URL considered by one crawl, and what became of it.

    The ledger behind "why isn't this page in my chatbot?". `blocks` holds the
    phase-1 extraction so phase 2 can do site-wide boilerplate removal and
    deduplication without refetching anything.
    """

    __tablename__ = "crawl_pages"
    __table_args__ = (
        ForeignKeyConstraint(
            ["job_id", "tenant_id"],
            ["ingestion_jobs.id", "ingestion_jobs.tenant_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["source_id", "tenant_id"],
            ["sources.id", "sources.tenant_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "tenant_id"],
            ["documents.id", "documents.tenant_id"],
            ondelete="SET NULL",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    job_id: Mapped[uuid.UUID]
    source_id: Mapped[uuid.UUID]
    url: Mapped[str]
    canonical_url: Mapped[str | None]
    depth: Mapped[int]
    discovered_from: Mapped[str | None]
    status: Mapped[str]
    reason: Mapped[str | None]
    http_status: Mapped[int | None]
    fetch_method: Mapped[str | None]
    content_hash: Mapped[str | None]
    etag: Mapped[str | None]
    last_modified: Mapped[str | None]
    sitemap_lastmod: Mapped[str | None]
    document_id: Mapped[uuid.UUID | None]
    blocks: Mapped[list[dict[str, object]] | None] = mapped_column(JSONB)
    word_count: Mapped[int | None]
    # Where the seconds went. Split three ways because the three have different
    # fixes: fetch_ms is the network and the politeness delay, browser_ms is the
    # Chromium fallback, extract_ms is our own parsing.
    fetch_ms: Mapped[int | None]
    browser_ms: Mapped[int | None]
    extract_ms: Mapped[int | None]
