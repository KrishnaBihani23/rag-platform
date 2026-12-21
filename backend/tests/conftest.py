from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncGenerator

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app

# psycopg's async mode is incompatible with Windows' default ProactorEventLoop.
# Only relevant for local dev/test on Windows; the Docker image runs on Linux, where
# the default loop is already compatible, so this is a no-op there.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@pytest.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
