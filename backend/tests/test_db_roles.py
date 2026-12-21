"""Protects Day 2's Row-Level Security: the runtime role must never be super/bypass-RLS."""

from __future__ import annotations

from sqlalchemy import text

from app.core.db import engine


async def test_runtime_role_is_rag_app_without_superuser_or_bypassrls() -> None:
    async with engine.connect() as conn:
        current_user = (await conn.execute(text("SELECT current_user"))).scalar_one()
        assert current_user == "rag_app"

        row = (
            await conn.execute(
                text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
            )
        ).one()
        rolsuper, rolbypassrls = row
        assert rolsuper is False
        assert rolbypassrls is False
