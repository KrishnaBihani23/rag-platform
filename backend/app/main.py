"""FastAPI application factory."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Registers every ORM model so Base.metadata is complete; see app/models.py.
# Aliased because a bare `import app.models` would bind the name `app` here and
# shadow this module's own `app = create_app()`.
from app import models as _models  # noqa: F401
from app.api.v1.router import api_v1_router
from app.core.config import assert_crawler_config, get_settings
from app.core.csrf import OriginCheckMiddleware
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestIDMiddleware


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    # Refuses to start with the SSRF guard disabled outside a test environment.
    # At boot, loudly, rather than at request time, quietly.
    assert_crawler_config(settings)

    app = FastAPI(title=settings.app_name)

    # Middleware runs outermost-last: RequestIDMiddleware is added last so it
    # wraps the others and every response (including a 403 from the origin check)
    # carries a request id.
    app.add_middleware(OriginCheckMiddleware, allowed_origin=settings.dashboard_origin)
    # Credentialed CORS cannot use a wildcard, and the dashboard is the only
    # browser client, so it is the entire allowlist.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.dashboard_origin],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIDMiddleware)

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix="/api/v1")

    return app


app = create_app()
