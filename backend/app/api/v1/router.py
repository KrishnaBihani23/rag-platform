"""Aggregates all v1 routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.health import router as health_router
from app.modules.auth.router import router as auth_router
from app.modules.evaluation.router import router as evaluation_router
from app.modules.generation.router import router as playground_router
from app.modules.ingestion.documents_router import router as documents_router
from app.modules.ingestion.router import router as knowledge_bases_router
from app.modules.ingestion.sources_router import router as sources_router
from app.modules.retrieval.router import router as retrieval_router
from app.modules.tenants.router import router as tenant_router
from app.modules.widget.dashboard import router as widget_dashboard_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router, tags=["health"])
api_v1_router.include_router(auth_router)
api_v1_router.include_router(tenant_router)
api_v1_router.include_router(knowledge_bases_router)
api_v1_router.include_router(documents_router)
api_v1_router.include_router(sources_router)
api_v1_router.include_router(playground_router)
api_v1_router.include_router(retrieval_router)
api_v1_router.include_router(evaluation_router)
api_v1_router.include_router(widget_dashboard_router)
