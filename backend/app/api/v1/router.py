"""Aggregates all v1 routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.health import router as health_router
from app.modules.auth.router import router as auth_router
from app.modules.ingestion.router import router as knowledge_bases_router
from app.modules.tenants.router import router as tenant_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router, tags=["health"])
api_v1_router.include_router(auth_router)
api_v1_router.include_router(tenant_router)
api_v1_router.include_router(knowledge_bases_router)
