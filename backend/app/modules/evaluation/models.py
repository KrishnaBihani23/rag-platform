"""Evaluation: the questions, the runs, and what each run scored.

Tenant-owned like everything else, because a dataset describes a customer's own
knowledge base - its questions name their courses and its reference answers quote
their fees - and a result holds the answers their bot gave.

`ref_document_id` carries no foreign key on purpose. A dataset must survive the
re-indexing or deletion of the document it was generated from; otherwise the
baseline a tuning decision was measured against quietly disappears the first time
someone re-uploads a prospectus. Ground truth is matched by quote containment
instead - see matching.py.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import TIMESTAMP, ForeignKey, ForeignKeyConstraint, Numeric
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import TimestampMixin, UUIDPKMixin


class EvalDataset(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "eval_datasets"
    __table_args__ = (
        ForeignKeyConstraint(
            ["kb_id", "tenant_id"],
            ["knowledge_bases.id", "knowledge_bases.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    kb_id: Mapped[uuid.UUID]
    name: Mapped[str]
    # 'generated' | 'manual' | 'mixed'
    origin: Mapped[str]


class EvalItem(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "eval_items"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dataset_id", "tenant_id"],
            ["eval_datasets.id", "eval_datasets.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    dataset_id: Mapped[uuid.UUID]
    question: Mapped[str]
    reference_answer: Mapped[str | None]
    # 'answerable' | 'unanswerable'
    kind: Mapped[str]
    # 'en' | 'hinglish' | 'hi'
    language: Mapped[str]
    ref_document_id: Mapped[uuid.UUID | None]
    # An exact span of the supporting chunk. The retrieval metrics count a chunk
    # as relevant when its normalised text CONTAINS this, which is what makes the
    # dataset survive a re-chunk.
    ref_quote: Mapped[str | None]
    # Generated items start unapproved: a model writing its own exam needs a human
    # to confirm the questions are fair before the numbers mean anything.
    approved: Mapped[bool] = mapped_column(default=False)
    # 'generated' | 'manual'
    origin: Mapped[str]


class EvalRun(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "eval_runs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dataset_id", "tenant_id"],
            ["eval_datasets.id", "eval_datasets.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    dataset_id: Mapped[uuid.UUID]
    label: Mapped[str]
    # The full config snapshot including overrides. A run whose configuration is
    # unknown is a number with no meaning.
    config: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    git_sha: Mapped[str | None]
    # 'queued' | 'running' | 'succeeded' | 'failed'
    status: Mapped[str]
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    cost_inr: Mapped[Decimal] = mapped_column(Numeric(12, 6), default=Decimal("0"))
    started_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class EvalResult(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "eval_results"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "tenant_id"],
            ["eval_runs.id", "eval_runs.tenant_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["item_id", "tenant_id"],
            ["eval_items.id", "eval_items.tenant_id"],
            ondelete="CASCADE",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id"))
    run_id: Mapped[uuid.UUID]
    item_id: Mapped[uuid.UUID]
    answer: Mapped[str | None]
    answer_status: Mapped[str | None]
    # The ranked lists behind this answer. jsonb, not a child table: written once,
    # read whole, never queried by chunk - and 30 rows per item per run would
    # otherwise be the biggest table in the schema within a week of tuning.
    retrieved: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    # Where the first relevant chunk appeared in each list. None means it never
    # did, at any k.
    hit_rank_fused: Mapped[int | None]
    hit_rank_reranked: Mapped[int | None]
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    first_token_ms: Mapped[int | None]
    total_ms: Mapped[int | None]
    tokens_in: Mapped[int | None]
    tokens_out: Mapped[int | None]
    cost_inr: Mapped[Decimal] = mapped_column(Numeric(12, 6), default=Decimal("0"))
