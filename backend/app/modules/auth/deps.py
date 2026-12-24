"""FastAPI dependencies: who is calling, and which tenant they are acting in.

The tenant NEVER comes from the client. It is read from the server-side session
row and then re-verified against `memberships` on every request, so revoking a
membership takes effect immediately even on a session that was issued while it
was still valid. A header or body field claiming a tenant is ignored entirely.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.tenancy import tenant_session, user_session
from app.modules.auth.sessions import (
    SESSION_COOKIE_NAME,
    global_session_factory,
    load_valid_session,
    touch_session,
)


@dataclass(frozen=True)
class Principal:
    user_id: UUID
    session_id: UUID
    tenant_id: UUID | None
    role: str | None


_UNAUTHENTICATED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required."
)


async def _membership_role(user_id: UUID, tenant_id: UUID) -> str | None:
    """Role of `user_id` in `tenant_id`, or None if they are not a member.

    Runs in a user_session: the memberships SELECT policy's own-row branch is
    what makes this readable without already holding a tenant context.
    """
    async with user_session(user_id) as session:
        role = await session.scalar(
            text("SELECT role FROM memberships WHERE tenant_id = :tid AND user_id = :uid"),
            {"tid": str(tenant_id), "uid": str(user_id)},
        )
    return str(role) if role is not None else None


async def get_current_principal(request: Request) -> Principal:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        raise _UNAUTHENTICATED

    async with global_session_factory() as session, session.begin():
        row = await load_valid_session(session, token)
        if row is None:
            raise _UNAUTHENTICATED
        await touch_session(session, row)
        user_id = row.user_id
        session_id = row.id
        active_tenant_id = row.active_tenant_id

    role: str | None = None
    tenant_id: UUID | None = None
    if active_tenant_id is not None:
        role = await _membership_role(user_id, active_tenant_id)
        # Membership gone => no tenant context at all, rather than a stale one.
        if role is not None:
            tenant_id = active_tenant_id

    return Principal(user_id=user_id, session_id=session_id, tenant_id=tenant_id, role=role)


CurrentPrincipal = Annotated[Principal, Depends(get_current_principal)]


async def get_tenant_principal(principal: CurrentPrincipal) -> Principal:
    """Principal that is guaranteed to have an active tenant."""
    if principal.tenant_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="No active tenant for this session."
        )
    return principal


TenantPrincipal = Annotated[Principal, Depends(get_tenant_principal)]


async def get_tenant_db(principal: TenantPrincipal) -> AsyncGenerator[AsyncSession, None]:
    """Yields a session whose transaction already has the RLS context applied."""
    assert principal.tenant_id is not None  # guaranteed by get_tenant_principal
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        yield session


def require_role(*roles: str) -> Callable[[Principal], Principal]:
    """Dependency factory for write endpoints: 403 unless the caller's role in the
    active tenant is one of `roles`."""
    allowed = frozenset(roles)

    def _dependency(principal: TenantPrincipal) -> Principal:
        if principal.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Your role does not allow this action.",
            )
        return principal

    return _dependency


TenantDb = Annotated[AsyncSession, Depends(get_tenant_db)]
