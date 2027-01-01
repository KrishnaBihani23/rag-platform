from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncGenerator, Generator

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app

# psycopg's async mode is incompatible with Windows' default ProactorEventLoop.
# Only relevant for local dev/test on Windows; the Docker image runs on Linux, where
# the default loop is already compatible, so this is a no-op there.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@pytest.fixture(autouse=True)
def _no_real_tracing(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """No test may ship a trace to a real backend.

    Belt and braces, applied to EVERY suite:

    * LANGFUSE_ENABLED is forced off, so get_exporter() builds a NullExporter.
    * The process-wide exporter is reset before and after each test, so a real
      one constructed by an earlier test cannot leak into a later one through
      module state.

    This exists because it already happened: the evaluation suite ran the real
    pipeline, which called finalise(), which read LANGFUSE_* from the developer's
    own .env and posted sixteen traces to Langfuse Cloud. A test run that talks
    to a third party can fail because somebody else's service is down, and it
    spends a quota nobody budgeted for.

    Tests that are ABOUT tracing opt back in and install a MemoryExporter.
    """
    from app.core.config import get_settings
    from app.core.observability import exporter as exporter_module

    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    # Automatic recalibration OFF. It generates fifteen questions with the
    # model and runs a retrieval for each, which turns every crawl or upload
    # test into minutes of work and a provider call it has no business making.
    # The calibration rules are tested directly in tests/rag/test_gate_zones.py.
    monkeypatch.setenv("CALIBRATION_AUTO_ENABLED", "false")
    get_settings.cache_clear()
    exporter_module.set_exporter(None)
    try:
        yield
    finally:
        exporter_module.set_exporter(None)
        get_settings.cache_clear()


@pytest.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
