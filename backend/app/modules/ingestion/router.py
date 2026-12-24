"""Tenant-scoped knowledge-base reads for the dashboard shell.

Day 3 scope is read-only: no source, crawl or document endpoints yet.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import select

from app.modules.auth.deps import TenantDb
from app.modules.ingestion.models import KnowledgeBase

router = APIRouter(tags=["knowledge-bases"])


class KnowledgeBaseResponse(BaseModel):
    id: UUID
    name: str
    active_index_version: int


@router.get("/knowledge-bases")
async def list_knowledge_bases(db: TenantDb) -> list[KnowledgeBaseResponse]:
    rows = (
        (await db.execute(select(KnowledgeBase).order_by(KnowledgeBase.created_at))).scalars().all()
    )
    return [
        KnowledgeBaseResponse(
            id=row.id, name=row.name, active_index_version=row.active_index_version
        )
        for row in rows
    ]
