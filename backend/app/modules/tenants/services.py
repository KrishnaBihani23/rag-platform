"""Signup-style flows: create a tenant and its default rows in one transaction.

No HTTP endpoint today (Day 2 scope) - this is the service function a future
signup endpoint, or a test, calls directly.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import func, select

from app.core.tenancy import tenant_session
from app.modules.auth.models import AppUser
from app.modules.billing.models import Plan, Subscription
from app.modules.ingestion.models import KnowledgeBase
from app.modules.tenants.models import Bot, Membership, Tenant
from app.modules.widget.defaults import DEFAULT_INSTITUTE_TYPE

_DEFAULT_PLAN_CODE = "pilot"


@dataclass(frozen=True)
class NewTenant:
    tenant_id: UUID
    user_id: UUID
    membership_id: UUID
    subscription_id: UUID
    knowledge_base_id: UUID
    bot_id: UUID
    bot_site_key: str


def _slugify(name: str, tenant_id: UUID) -> str:
    base = "-".join(name.lower().split()) or "tenant"
    # tenant_id's hex suffix keeps this unique even for repeated names (e.g. tests).
    return f"{base}-{tenant_id.hex[:8]}"


async def create_tenant_with_defaults(
    name: str,
    owner_email: str,
    *,
    owner_full_name: str | None = None,
    owner_password_hash: str | None = None,
) -> NewTenant:
    """Creates, in ONE transaction (tenant_session's WITH CHECK requires the
    tenant_id generated below to already be the active context): the owner
    app_user (if one doesn't already exist for this email), the tenant, the
    owner's membership, a pilot subscription, a default knowledge base, and a
    default bot with a generated site_key. Rolls back entirely on any error.
    """
    tenant_id = uuid4()

    async with tenant_session(tenant_id) as session:
        user = await session.scalar(
            select(AppUser).where(func.lower(AppUser.email) == owner_email.lower())
        )
        if user is None:
            user = AppUser(
                email=owner_email,
                full_name=owner_full_name,
                password_hash=owner_password_hash,
            )
            session.add(user)
            await session.flush()

        tenant = Tenant(
            id=tenant_id,
            name=name,
            slug=_slugify(name, tenant_id),
            vertical="education",
            status="active",
        )
        session.add(tenant)
        # Flushed before anything FK-referencing it: there's no relationship()
        # between these models (plain FK columns only), so the unit of work has
        # no dependency info to order INSERTs correctly on its own - without
        # this, a later autoflush can send the membership/subscription/
        # knowledge_base INSERTs before the tenant's, which Postgres rejects.
        await session.flush()

        membership = Membership(tenant_id=tenant_id, user_id=user.id, role="owner")
        session.add(membership)

        plan = await session.scalar(select(Plan).where(Plan.code == _DEFAULT_PLAN_CODE))
        if plan is None:
            raise RuntimeError(f"no plan with code={_DEFAULT_PLAN_CODE!r}; seed migration missing?")
        subscription = Subscription(tenant_id=tenant_id, plan_id=plan.id, status="trial")
        session.add(subscription)

        knowledge_base = KnowledgeBase(
            tenant_id=tenant_id,
            name=f"{name} Knowledge Base",
            active_index_version=1,
            pipeline_config={},
        )
        session.add(knowledge_base)
        await session.flush()

        bot = Bot(
            tenant_id=tenant_id,
            kb_id=knowledge_base.id,
            name=f"{name} Bot",
            site_key=f"pk_{secrets.token_urlsafe(16)}",
            allowed_domains=[],
            # Seeded from the account name, and editable in Settings. Retrieval
            # substitutes it for "the college" before embedding, so a bot with no
            # name configured cannot answer "where is the college" at all - see
            # retrieval/query_rewrite.py. institute_type picks the default welcome
            # message and suggested questions, which are wrong in different ways
            # for a college and a coaching class.
            config={
                "institute_name": name,
                "institute_aliases": [],
                "institute_type": DEFAULT_INSTITUTE_TYPE,
            },
            status="draft",
        )
        session.add(bot)

        await session.flush()

        return NewTenant(
            tenant_id=tenant_id,
            user_id=user.id,
            membership_id=membership.id,
            subscription_id=subscription.id,
            knowledge_base_id=knowledge_base.id,
            bot_id=bot.id,
            bot_site_key=bot.site_key,
        )
