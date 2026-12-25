"""Authentication and registration endpoints.

Every response that establishes identity does so through the `rs_session`
cookie; no endpoint here accepts a tenant id, user id or role from the client.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

import structlog
from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.core.tenancy import user_session
from app.modules.auth import ratelimit
from app.modules.auth.deps import CurrentPrincipal
from app.modules.auth.mail import build_verification_url, get_mail_sender
from app.modules.auth.models import AppUser, EmailVerificationToken
from app.modules.auth.passwords import (
    MIN_PASSWORD_LENGTH,
    consume_dummy_verification,
    hash_password,
    verify_password,
)
from app.modules.auth.sessions import (
    SESSION_COOKIE_NAME,
    SESSION_LIFETIME,
    create_session,
    global_session_factory,
    hash_token,
    revoke_session,
    set_active_tenant,
)
from app.modules.tenants.services import create_tenant_with_defaults

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

EMAIL_VERIFICATION_LIFETIME = timedelta(hours=24)

# One message for "no such email" and "wrong password" alike: distinguishing them
# turns the login form into a user-enumeration oracle.
_INVALID_CREDENTIALS = "Invalid email or password."


# --- request/response models ------------------------------------------------


class SignupRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=200)
    email: EmailStr
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=1024)
    institute_name: str = Field(min_length=1, max_length=200)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=1024)


class SwitchTenantRequest(BaseModel):
    tenant_id: UUID


class VerifyEmailRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)


class TenantSummary(BaseModel):
    id: UUID
    name: str
    role: str


class UserSummary(BaseModel):
    id: UUID
    email: str
    full_name: str | None
    email_verified: bool


class MeResponse(BaseModel):
    user: UserSummary
    active_tenant: TenantSummary | None
    tenants: list[TenantSummary]


# --- helpers ----------------------------------------------------------------


def _client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def _set_session_cookie(response: Response, token: str, max_age_seconds: int) -> None:
    settings = get_settings()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age_seconds,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    settings = get_settings()
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
    )


async def _issue_verification_email(user_id: UUID, email: str) -> None:
    """Creates a single-use token and hands the link to the mail backend. Only
    the hash is stored, exactly like a session token."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    async with global_session_factory() as session, session.begin():
        session.add(
            EmailVerificationToken(
                user_id=user_id,
                token_hash=token_hash,
                expires_at=datetime.now(UTC) + EMAIL_VERIFICATION_LIFETIME,
            )
        )

    settings = get_settings()
    await get_mail_sender().send_verification_email(
        to_email=email,
        verification_url=build_verification_url(settings.dashboard_origin, raw_token),
    )


async def _tenants_for_user(user_id: UUID) -> list[TenantSummary]:
    async with user_session(user_id) as session:
        rows = (
            await session.execute(
                text(
                    "SELECT t.id, t.name, m.role FROM tenants t "
                    "JOIN memberships m ON m.tenant_id = t.id "
                    "WHERE m.user_id = :uid ORDER BY m.created_at"
                ),
                {"uid": str(user_id)},
            )
        ).all()
    return [TenantSummary(id=row[0], name=row[1], role=row[2]) for row in rows]


async def _first_tenant_id(user_id: UUID) -> UUID | None:
    async with user_session(user_id) as session:
        tenant_id = await session.scalar(
            text(
                "SELECT tenant_id FROM memberships WHERE user_id = :uid "
                "ORDER BY created_at LIMIT 1"
            ),
            {"uid": str(user_id)},
        )
    return UUID(str(tenant_id)) if tenant_id is not None else None


async def _load_user(user_id: UUID) -> AppUser | None:
    async with global_session_factory() as session:
        user: AppUser | None = await session.scalar(select(AppUser).where(AppUser.id == user_id))
    return user


# --- endpoints ---------------------------------------------------------------


@router.post("/signup", status_code=status.HTTP_201_CREATED)
async def signup(payload: SignupRequest, request: Request, response: Response) -> MeResponse:
    email = payload.email.strip().lower()
    ip = _client_ip(request)

    if not (await ratelimit.check_signup_allowed(ip)).allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many accounts created from this network. Try again later.",
        )

    # Counted before any work, so EVERY attempt counts - including one that goes
    # on to fail. A duplicate-email attempt is refused with 409, which makes this
    # endpoint a user-enumeration oracle; capping attempts caps that too, and an
    # attempt that dies mid-way still consumed what this limit protects.
    await ratelimit.record_signup(ip)

    async with global_session_factory() as session:
        existing = await session.scalar(
            select(AppUser.id).where(func.lower(AppUser.email) == email)
        )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    try:
        created = await create_tenant_with_defaults(
            name=payload.institute_name,
            owner_email=email,
            owner_full_name=payload.full_name.strip(),
            owner_password_hash=hash_password(payload.password),
        )
    except IntegrityError as exc:
        # Lost the race against a concurrent signup; the unique index on
        # lower(email) is the real guard, the check above is just the fast path.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    async with global_session_factory() as session, session.begin():
        issued = await create_session(
            session,
            user_id=created.user_id,
            active_tenant_id=created.tenant_id,
            ip=ip,
            user_agent=request.headers.get("user-agent"),
        )

    _set_session_cookie(response, issued.token, int(SESSION_LIFETIME.total_seconds()))
    await _issue_verification_email(created.user_id, email)
    logger.info("signup", user_id=str(created.user_id), tenant_id=str(created.tenant_id))

    tenants = await _tenants_for_user(created.user_id)
    active = next((t for t in tenants if t.id == created.tenant_id), None)
    return MeResponse(
        user=UserSummary(
            id=created.user_id,
            email=email,
            full_name=payload.full_name.strip(),
            email_verified=False,
        ),
        active_tenant=active,
        tenants=tenants,
    )


@router.post("/login")
async def login(payload: LoginRequest, request: Request, response: Response) -> MeResponse:
    email = payload.email.strip().lower()
    ip = _client_ip(request)

    decision = await ratelimit.check_login_allowed(email, ip)
    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Try again later.",
        )

    async with global_session_factory() as session:
        user = await session.scalar(select(AppUser).where(func.lower(AppUser.email) == email))

    if user is None:
        # Spend comparable time to a real verification so timing does not leak
        # whether the account exists.
        consume_dummy_verification()
        await ratelimit.record_failed_login(email, ip)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_INVALID_CREDENTIALS)

    if not verify_password(payload.password, user.password_hash):
        await ratelimit.record_failed_login(email, ip)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_INVALID_CREDENTIALS)

    await ratelimit.clear_login_failures(email, ip)

    active_tenant_id = await _first_tenant_id(user.id)
    async with global_session_factory() as session, session.begin():
        issued = await create_session(
            session,
            user_id=user.id,
            active_tenant_id=active_tenant_id,
            ip=ip,
            user_agent=request.headers.get("user-agent"),
        )

    _set_session_cookie(response, issued.token, int(SESSION_LIFETIME.total_seconds()))
    logger.info("login", user_id=str(user.id))

    tenants = await _tenants_for_user(user.id)
    active = next((t for t in tenants if t.id == active_tenant_id), None)
    return MeResponse(
        user=UserSummary(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            email_verified=user.email_verified_at is not None,
        ),
        active_tenant=active,
        tenants=tenants,
    )


@router.post("/logout")
async def logout(response: Response, principal: CurrentPrincipal) -> dict[str, str]:
    async with global_session_factory() as session, session.begin():
        await revoke_session(session, principal.session_id)
    _clear_session_cookie(response)
    return {"status": "ok"}


@router.get("/me")
async def me(principal: CurrentPrincipal) -> MeResponse:
    user = await _load_user(principal.user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required."
        )

    tenants = await _tenants_for_user(principal.user_id)
    active = next((t for t in tenants if t.id == principal.tenant_id), None)
    return MeResponse(
        user=UserSummary(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            email_verified=user.email_verified_at is not None,
        ),
        active_tenant=active,
        tenants=tenants,
    )


@router.post("/switch-tenant")
async def switch_tenant(payload: SwitchTenantRequest, principal: CurrentPrincipal) -> MeResponse:
    tenants = await _tenants_for_user(principal.user_id)
    target = next((t for t in tenants if t.id == payload.tenant_id), None)
    if target is None:
        # 404, never 403: a tenant the caller has no membership in must be
        # indistinguishable from one that does not exist.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    async with global_session_factory() as session, session.begin():
        await set_active_tenant(session, principal.session_id, target.id)

    user = await _load_user(principal.user_id)
    assert user is not None  # the session we just read belongs to this user
    return MeResponse(
        user=UserSummary(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            email_verified=user.email_verified_at is not None,
        ),
        active_tenant=target,
        tenants=tenants,
    )


@router.post("/verify-email")
async def verify_email(payload: VerifyEmailRequest) -> dict[str, str]:
    token_hash = hash_token(payload.token)
    now = datetime.now(UTC)

    async with global_session_factory() as session, session.begin():
        row = await session.scalar(
            select(EmailVerificationToken).where(EmailVerificationToken.token_hash == token_hash)
        )
        if row is None or row.used_at is not None or row.expires_at <= now:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This verification link is invalid or has expired.",
            )

        await session.execute(
            update(EmailVerificationToken)
            .where(EmailVerificationToken.id == row.id)
            .values(used_at=now)
        )
        await session.execute(
            update(AppUser)
            .where(AppUser.id == row.user_id, AppUser.email_verified_at.is_(None))
            .values(email_verified_at=now)
        )

    return {"status": "ok"}


@router.post("/resend-verification")
async def resend_verification(principal: CurrentPrincipal) -> dict[str, str]:
    user = await _load_user(principal.user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required."
        )
    if user.email_verified_at is not None:
        return {"status": "already_verified"}

    decision = await ratelimit.check_resend_allowed(user.email)
    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many verification emails requested. Try again later.",
        )

    await ratelimit.record_resend(user.email)
    await _issue_verification_email(user.id, user.email)
    return {"status": "sent"}
