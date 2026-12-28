"""Imports every ORM model, so Base.metadata is always complete.

SQLAlchemy resolves a string ForeignKey like ForeignKey("tenants.id") lazily, by
looking the table up in Base.metadata at mapper-configuration time. If the module
defining Tenant was never imported, that lookup fails with

    NoReferencedTableError: Foreign key associated with column
    'chunks.tenant_id' could not find table 'tenants'

The API process never hit this because importing its routers happens to pull in
every model. The CELERY WORKER did: it imports only the ingestion task, which
imports only the ingestion models, so `tenants` was missing and the very first
query against `chunks` failed - with a confusing error, in a background process,
long after the HTTP request had returned 202.

So rather than relying on any entry point's import graph, every entry point
imports THIS module. Nothing here is re-exported for convenience; the imports are
the entire point.
"""

from __future__ import annotations

from app.modules.auth.models import AppUser, EmailVerificationToken, UserSession
from app.modules.billing.models import Plan, Subscription
from app.modules.evaluation.models import EvalDataset, EvalItem, EvalResult, EvalRun
from app.modules.generation.models import Conversation, Message, MessageSource
from app.modules.ingestion.models import (
    Chunk,
    CrawlPage,
    Document,
    IngestionJob,
    KnowledgeBase,
    Source,
)
from app.modules.tenants.models import Bot, Membership, Tenant
from app.modules.widget.models import Lead, WidgetSessionEvent

__all__ = [
    "AppUser",
    "Bot",
    "Chunk",
    "Conversation",
    "CrawlPage",
    "Document",
    "EmailVerificationToken",
    "EvalDataset",
    "EvalItem",
    "EvalResult",
    "EvalRun",
    "IngestionJob",
    "KnowledgeBase",
    "Lead",
    "Message",
    "MessageSource",
    "Membership",
    "Plan",
    "Source",
    "Subscription",
    "Tenant",
    "WidgetSessionEvent",
    "UserSession",
]
