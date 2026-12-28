"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

# Registers every ORM model so Base.metadata is complete; see app/models.py.
# Aliased because a bare `import app.models` would bind the name `app` here and
# shadow this module's own `app = create_app()`.
from app import models as _models  # noqa: F401
from app.api.v1.router import api_v1_router
from app.core.config import assert_crawler_config, assert_reranker_config, get_settings
from app.core.csrf import OriginCheckMiddleware, ScopedCORSMiddleware
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestIDMiddleware
from app.modules.widget.cors import WidgetErrorCORS
from app.modules.widget.dashboard import assets_router as widget_assets_router
from app.modules.widget.frame import router as widget_frame_router
from app.modules.widget.router import router as widget_router
from app.modules.widget.tokens import assert_widget_secret

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Warms the reranker before the first request.

    In a thread, because loading the ONNX model takes ~8 seconds and blocking the
    event loop for that long would make every health check time out during a
    rolling deploy. A failure is logged and ignored: reranking is loaded lazily on
    first use anyway, so a warm-up problem must not stop the API from serving.
    """
    import asyncio

    from app.core.config import get_settings
    from app.modules.ingestion.embedding import get_embedder
    from app.modules.retrieval.rerank import preload_reranker

    try:
        load_ms = await asyncio.to_thread(preload_reranker)
        if load_ms:
            logger.info("reranker_preloaded", load_ms=load_ms)
    except Exception as exc:  # noqa: BLE001 - an optimisation, never fatal
        logger.warning("reranker_preload_failed", error=str(exc))

    # And the embedder, for the same reason. Measured on the live run: the first
    # question of a fresh API process spent 10.4 of its 14.3 seconds inside the
    # first embed call - almost all of it importing litellm - while every later
    # question embedded in about 300 ms. That cost belongs at boot, not on a
    # visitor's first question.
    if get_settings().embedder.strip().lower() != "fake":
        try:
            embedder = get_embedder()
            warm = getattr(embedder, "warm_up", None)
            if callable(warm):
                await asyncio.to_thread(warm)
                logger.info("embedder_preloaded", model=embedder.model_name)
        except Exception as exc:  # noqa: BLE001 - never fatal
            logger.warning("embedder_preload_failed", error=str(exc))

    try:
        yield
    finally:
        # Traces are buffered and sent in the background, so a process that
        # exits without draining loses the traces for the last requests of every
        # deploy - which are exactly the ones a rollback decision needs.
        from app.core.observability.exporter import flush_traces

        await asyncio.to_thread(flush_traces)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    # Refuses to start with the SSRF guard disabled outside a test environment.
    # At boot, loudly, rather than at request time, quietly.
    assert_crawler_config(settings)
    # And refuses a reranker whose model is not in the image, rather than
    # discovering that on a visitor's first question.
    assert_reranker_config(settings)
    # And a real signing secret for the public widget's tokens.
    assert_widget_secret(settings)

    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    # Middleware runs outermost-last: RequestIDMiddleware is added last so it
    # wraps the others and every response (including a 403 from the origin check)
    # carries a request id.
    app.add_middleware(OriginCheckMiddleware, allowed_origin=settings.dashboard_origin)
    # Credentialed CORS cannot use a wildcard, and the dashboard is the only
    # browser client, so it is the entire allowlist.
    # SCOPED to /api/v1. Starlette's CORSMiddleware answers preflights itself
    # and returns 400 for an origin outside its allowlist, so mounted app-wide it
    # would reject every widget preflight from a customer's website before the
    # widget's own handler - which knows that bot's allowed origins - could run.
    app.add_middleware(
        ScopedCORSMiddleware,
        allow_origins=[settings.dashboard_origin],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(WidgetErrorCORS)
    app.add_middleware(RequestIDMiddleware)

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix="/api/v1")
    # The public widget. No cookies, no CSRF (scoped out above), its own
    # per-endpoint CORS.
    app.include_router(widget_router)
    app.include_router(widget_frame_router)
    app.include_router(widget_assets_router)

    return app


app = create_app()
