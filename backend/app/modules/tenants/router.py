"""Tenant-scoped reads for the dashboard shell.

Every handler takes its session from get_tenant_db, so the RLS context is already
applied: none of these queries filter by tenant_id themselves, and none of them
can be made to return another tenant's row. An id belonging to another tenant is
simply not visible, which is why "not found" and "not yours" are the same 404 -
a 403 would confirm the row exists.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select

from app.modules.auth.deps import TenantDb, TenantPrincipal
from app.modules.tenants.models import Bot, Tenant

router = APIRouter(tags=["tenant"])


class TenantResponse(BaseModel):
    id: UUID
    name: str
    slug: str
    vertical: str
    status: str
    role: str | None


class BotResponse(BaseModel):
    id: UUID
    name: str
    status: str
    kb_id: UUID
    site_key: str
    allowed_domains: list[str]


@router.get("/tenant")
async def get_active_tenant(principal: TenantPrincipal, db: TenantDb) -> TenantResponse:
    # Filtered explicitly, unlike the other handlers here: the tenants SELECT
    # policy intentionally ALSO matches every tenant the caller is a member of
    # (that is what powers the tenant switcher), so RLS alone does not narrow
    # this to one row for a multi-tenant user. bots/knowledge_bases have no such
    # membership branch, so for those the policy is the only filter needed.
    tenant = await db.scalar(select(Tenant).where(Tenant.id == principal.tenant_id))
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")
    return TenantResponse(
        id=tenant.id,
        name=tenant.name,
        slug=tenant.slug,
        vertical=tenant.vertical,
        status=tenant.status,
        role=principal.role,
    )


@router.get("/bots")
async def list_bots(db: TenantDb) -> list[BotResponse]:
    bots = (await db.execute(select(Bot).order_by(Bot.created_at))).scalars().all()
    return [
        BotResponse(
            id=bot.id,
            name=bot.name,
            status=bot.status,
            kb_id=bot.kb_id,
            site_key=bot.site_key,
            allowed_domains=list(bot.allowed_domains),
        )
        for bot in bots
    ]


@router.get("/bots/{bot_id}")
async def get_bot(bot_id: UUID, db: TenantDb) -> BotResponse:
    bot = await db.scalar(select(Bot).where(Bot.id == bot_id))
    if bot is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Bot not found.")
    return BotResponse(
        id=bot.id,
        name=bot.name,
        status=bot.status,
        kb_id=bot.kb_id,
        site_key=bot.site_key,
        allowed_domains=list(bot.allowed_domains),
    )
