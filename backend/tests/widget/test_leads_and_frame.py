"""Test groups 6 and 7: leads, and the frame page's security headers."""

from __future__ import annotations

import csv
import io
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select, text

from app.core.config import get_settings
from app.core.tenancy import tenant_session
from app.modules.widget import limits
from app.modules.widget.models import Lead
from tests.widget.conftest import (
    ALLOWED_DOMAIN,
    bearer,
    make_token,
    seed_bot,
)

pytestmark = pytest.mark.db

GOOD_LEAD = {
    "name": "Priya Sharma",
    "phone": "98765 43210",
    "email": "Priya@Example.com",
    "course_interest": "Full Stack Java",
    "consent": True,
    "page_url": "https://www.example.com/courses",
}


async def _post_lead(api: AsyncClient, token: str, **overrides: Any) -> Any:
    return await api.post(
        "/w/v1/leads",
        json={**GOOD_LEAD, **overrides},
        headers={
            **bearer(token),
            "User-Agent": "TestBrowser/1.0",
            "X-Forwarded-For": "198.51.100.9",
        },
    )


async def _leads(bot: dict[str, Any]) -> list[Lead]:
    async with tenant_session(bot["tenant_id"]) as session:
        return list((await session.execute(select(Lead).order_by(Lead.created_at))).scalars().all())


# --- group 6: leads -----------------------------------------------------------------


async def test_a_valid_lead_is_stored_with_its_consent_and_a_hashed_address(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    response = await _post_lead(api, make_token(bot))
    assert response.status_code == 201

    [lead] = await _leads(bot)
    assert lead.name == "Priya Sharma"
    assert lead.phone == "9876543210", "normalised to bare digits"
    assert lead.email == "priya@example.com"
    assert lead.course_interest == "Full Stack Java"
    assert lead.page_url == "https://www.example.com/courses"
    assert lead.user_agent == "TestBrowser/1.0"
    # The default wording names the institute: "I agree to be contacted" by an
    # unnamed party is not meaningful consent.
    assert "may contact me about admissions" in lead.consent_text
    assert lead.consent_at is not None
    # Hashed, never raw.
    assert lead.ip_hash and "198.51.100.9" not in lead.ip_hash
    assert lead.ip_hash == limits.hash_ip("198.51.100.9")


async def test_the_consent_text_stored_is_the_text_that_was_configured(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    """Verbatim. Consent is a claim about what this person was shown, and a
    settings edit next month must not rewrite it."""
    wording = "I consent to Demo Tech Academy calling me about the January batch."
    configured = await seed_bot(owner, config={"lead_form": {"consent_text": wording}})
    await _post_lead(api, make_token(configured))

    [lead] = await _leads(configured)
    assert lead.consent_text == wording


async def test_a_lead_without_consent_is_refused(api: AsyncClient, bot: dict[str, Any]) -> None:
    for consent in (False,):
        response = await _post_lead(api, make_token(bot), consent=consent)
        assert response.status_code == 422
    assert await _leads(bot) == [], "nothing may be stored without consent"


async def test_a_lead_with_the_consent_field_missing_is_refused(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    payload = {k: v for k, v in GOOD_LEAD.items() if k != "consent"}
    response = await api.post("/w/v1/leads", json=payload, headers=bearer(make_token(bot)))
    assert response.status_code == 422
    assert await _leads(bot) == []


@pytest.mark.parametrize(
    "phone",
    [
        "12345",  # too short
        "5876543210",  # starts with 5: not a mobile range
        "0123456789",
        "98765432101",  # 11 digits
        "abcdefghij",
        "",
    ],
)
async def test_an_invalid_indian_mobile_is_refused(
    api: AsyncClient, bot: dict[str, Any], phone: str
) -> None:
    response = await _post_lead(api, make_token(bot), phone=phone)
    assert response.status_code == 422
    assert await _leads(bot) == []


@pytest.mark.parametrize(
    ("typed", "stored"),
    [
        ("9876543210", "9876543210"),
        ("+91 98765 43210", "9876543210"),
        ("+919876543210", "9876543210"),
        ("09876543210", "9876543210"),
        ("6000000000", "6000000000"),
        ("7000000000", "7000000000"),
    ],
)
async def test_the_accepted_phone_formats_normalise_to_ten_digits(
    api: AsyncClient, bot: dict[str, Any], typed: str, stored: str
) -> None:
    assert (await _post_lead(api, make_token(bot), phone=typed)).status_code == 201
    [lead] = await _leads(bot)
    assert lead.phone == stored


async def test_an_invalid_email_is_refused_but_an_absent_one_is_fine(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    assert (await _post_lead(api, make_token(bot), email="not-an-email")).status_code == 422
    assert (await _post_lead(api, make_token(bot, visitor_id="v2"), email=None)).status_code == 201


async def test_the_fourth_lead_from_one_visitor_in_a_day_is_refused(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    token = make_token(bot, visitor_id="enthusiast")
    for _ in range(limits.LEADS_PER_VISITOR_PER_DAY):
        assert (await _post_lead(api, token)).status_code == 201

    refused = await _post_lead(api, token)
    assert refused.status_code == 429
    assert len(await _leads(bot)) == 3


async def test_a_different_visitor_is_not_affected_by_anothers_lead_limit(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    for _ in range(limits.LEADS_PER_VISITOR_PER_DAY + 1):
        await _post_lead(api, make_token(bot, visitor_id="first"))
    assert (await _post_lead(api, make_token(bot, visitor_id="second"))).status_code == 201


async def test_a_lead_needs_a_valid_token(api: AsyncClient, bot: dict[str, Any]) -> None:
    response = await api.post("/w/v1/leads", json=GOOD_LEAD)
    assert response.status_code == 401
    assert await _leads(bot) == []


async def test_a_lead_carries_the_question_that_came_before_it(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any], fake_llm: Any
) -> None:
    """What the person wanted is the difference between ringing back with "you
    enquired on our website" and "you asked about the weekend batch fee"."""
    import json

    token = make_token(bot, visitor_id="curious")
    chat = await api.post(
        "/w/v1/chat",
        json={"message": "What is the weekend batch fee?"},
        headers=bearer(token),
    )
    meta = next(
        json.loads(line[6:])
        for line in chat.text.split("\n")
        if line.startswith("data: ") and "conversation_id" in line
    )
    await _post_lead(api, token, conversation_id=meta["conversation_id"])

    listed = await api.get("/api/v1/leads", headers=origin_headers)
    assert listed.status_code == 200
    assert listed.json()["items"][0]["question_before"] == "What is the weekend batch fee?"


async def test_leads_are_listed_newest_first_with_full_numbers_for_the_owner(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    await _post_lead(api, make_token(bot, visitor_id="a"), name="First", phone="9876543210")
    await _post_lead(api, make_token(bot, visitor_id="b"), name="Second", phone="9123456789")

    body = (await api.get("/api/v1/leads", headers=origin_headers)).json()
    assert [item["name"] for item in body["items"]] == ["Second", "First"]
    assert body["items"][0]["phone"] == "9123456789"
    assert body["total"] == 2


async def _become_viewer(owner: dict[str, Any]) -> None:
    from uuid import UUID

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        result = await session.execute(
            text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :t"),
            {"t": owner["tenant_id"]},
        )
    assert result.rowcount == 1


async def test_a_viewer_sees_masked_phone_numbers_and_no_email(
    api: AsyncClient,
    origin_headers: dict[str, str],
    owner: dict[str, Any],
    bot: dict[str, Any],
) -> None:
    await _post_lead(api, make_token(bot), phone="9876543210")
    await _become_viewer(owner)

    item = (await api.get("/api/v1/leads", headers=origin_headers)).json()["items"][0]
    assert item["phone"] == "98XXXXXX10"
    assert "7654" not in item["phone"]
    assert item["email"] is None
    assert item["name"] == "Priya Sharma", "they can still see that enquiries are arriving"


async def test_csv_export_is_for_owners_and_admins_only(
    api: AsyncClient,
    origin_headers: dict[str, str],
    owner: dict[str, Any],
    bot: dict[str, Any],
) -> None:
    await _post_lead(api, make_token(bot))

    exported = await api.get("/api/v1/leads/export.csv", headers=origin_headers)
    assert exported.status_code == 200
    assert exported.headers["content-type"].startswith("text/csv")
    assert "attachment" in exported.headers["content-disposition"]
    rows = list(csv.reader(io.StringIO(exported.text)))
    assert rows[0][:3] == ["Date", "Name", "Phone"]
    assert rows[1][1:3] == ["Priya Sharma", "9876543210"]
    assert "may contact me about admissions" in rows[1][7]

    await _become_viewer(owner)
    refused = await api.get("/api/v1/leads/export.csv", headers=origin_headers)
    assert refused.status_code == 403


async def test_a_spreadsheet_formula_in_a_name_is_neutralised_in_the_export(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    """A lead's name is typed by a stranger and the export is opened in Excel by
    the institute's staff."""
    await _post_lead(api, make_token(bot), name='=HYPERLINK("https://evil.example","click")')
    exported = await api.get("/api/v1/leads/export.csv", headers=origin_headers)
    rows = list(csv.reader(io.StringIO(exported.text)))
    assert rows[1][1].startswith("'="), "the cell must be forced to text"


async def test_leads_are_not_visible_across_tenants(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    from uuid import uuid4

    from app.modules.tenants.services import create_tenant_with_defaults

    await _post_lead(api, make_token(bot))
    other = await create_tenant_with_defaults(
        name="Other", owner_email=f"other-{uuid4().hex[:6]}@example.com"
    )
    async with tenant_session(other.tenant_id) as session:
        assert (await session.execute(select(Lead))).scalars().all() == []


# --- group 7: the frame page ------------------------------------------------------------


def _directive(csp: str, name: str) -> str:
    for part in csp.split(";"):
        part = part.strip()
        if part.startswith(name + " "):
            return part[len(name) + 1 :]
    raise AssertionError(f"{name} not in {csp!r}")


async def test_frame_ancestors_are_exactly_the_bots_allowed_origins(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    """Exactly, not approximately: so even a leaked site key cannot be framed
    into an attacker's page."""
    configured = await seed_bot(
        owner, domains=["https://example.com", "https://www.institute.edu.in"]
    )
    response = await api.get(f"/w/frame/{configured['site_key']}")

    assert response.status_code == 200
    ancestors = _directive(response.headers["content-security-policy"], "frame-ancestors")
    assert set(ancestors.split()) == {
        "https://example.com",
        "https://www.institute.edu.in",
        get_settings().dashboard_origin,
    }
    assert "*" not in ancestors.replace("*.", ""), "no bare wildcard"
    assert "https://evil.com" not in ancestors


async def test_a_wildcard_entry_becomes_a_scoped_frame_ancestor(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    configured = await seed_bot(owner, domains=["*.institute.edu.in"])
    response = await api.get(f"/w/frame/{configured['site_key']}")
    ancestors = _directive(response.headers["content-security-policy"], "frame-ancestors")
    assert "https://*.institute.edu.in" in ancestors.split()


async def test_a_bot_with_no_domains_can_only_be_framed_by_the_dashboard(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    unconfigured = await seed_bot(owner, domains=[])
    response = await api.get(f"/w/frame/{unconfigured['site_key']}")
    ancestors = _directive(response.headers["content-security-policy"], "frame-ancestors")
    assert ancestors.split() == [get_settings().dashboard_origin]


async def test_the_frame_has_the_full_set_of_security_headers(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    response = await api.get(f"/w/frame/{bot['site_key']}")
    assert response.status_code == 200
    headers = response.headers

    csp = headers["content-security-policy"]
    assert _directive(csp, "default-src") == "'self'"
    assert _directive(csp, "script-src") == "'self'", "no inline or remote script, ever"
    assert _directive(csp, "connect-src") == "'self'"
    assert _directive(csp, "img-src") == "'self' data:"
    assert _directive(csp, "object-src") == "'none'"
    assert _directive(csp, "base-uri") == "'none'"
    assert "'unsafe-eval'" not in csp
    assert "script-src 'self' 'unsafe-inline'" not in csp

    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "no-store" in headers["cache-control"]
    assert "geolocation=()" in headers["permissions-policy"]


async def test_an_unknown_or_disabled_bot_gets_a_404_page(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    unknown = await api.get("/w/frame/pk_nope")
    assert unknown.status_code == 404
    assert unknown.headers["x-content-type-options"] == "nosniff"
    assert "frame-ancestors" not in unknown.headers.get("content-security-policy", "")

    disabled = await seed_bot(owner, status="disabled")
    assert (await api.get(f"/w/frame/{disabled['site_key']}")).status_code == 404


async def test_the_frame_shell_embeds_no_inline_script_and_no_site_data_beyond_the_key(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    html = (await api.get(f"/w/frame/{bot['site_key']}")).text
    assert f'data-site-key="{bot["site_key"]}"' in html
    # Every <script> has a src: nothing inline for an injected tag to hide among.
    import re

    for tag in re.findall(r"<script\b[^>]*>", html):
        assert "src=" in tag, f"inline script in the frame: {tag}"
    assert ALLOWED_DOMAIN not in html, "the allowlist must not appear in the page"


async def test_the_public_config_returns_only_public_fields(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    """An explicit allowlist of fields, not a serialiser exclusion: the cost of a
    mistake here is publishing it to anyone holding a site key."""
    configured = await seed_bot(
        owner,
        config={
            "display_name": "Demo Tech",
            "welcome_message": "Welcome!",
            "fallback_message": "INTERNAL fallback text",
            "tone": "INTERNAL tone instructions",
        },
    )
    response = await api.get(f"/w/v1/config/{configured['site_key']}")

    assert response.status_code == 200
    assert "max-age=300" in response.headers["cache-control"]
    body = response.json()
    assert body["display_name"] == "Demo Tech"
    assert body["welcome_message"] == "Welcome!"
    assert set(body) == {
        "enabled",
        "display_name",
        "logo_url",
        "primary_colour",
        "position",
        "welcome_message",
        "launcher_label",
        "suggested_questions",
        "lead_form",
        "contact_phone",
        "status",
    }
    assert "INTERNAL" not in response.text
    assert "allowed_domains" not in response.text
    assert "tenant" not in response.text


async def test_a_disallowed_origin_gets_nothing_but_enabled_false(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    """A stranger who copied the snippet must not read the institute's chatbot
    name, colours or welcome text - and the loader must be told to stop BEFORE it
    makes a request that would fail and print to the host page's console."""
    configured = await seed_bot(
        owner, config={"display_name": "Demo Tech", "welcome_message": "Private welcome"}
    )
    for origin in ("https://evil.com", "https://example.com.evil.com", "null"):
        response = await api.get(
            f"/w/v1/config/{configured['site_key']}", headers={"Origin": origin}
        )
        assert response.status_code == 200
        assert response.json() == {"enabled": False}, origin
        assert "Demo Tech" not in response.text
        assert "Private welcome" not in response.text
        # Keyed on Origin, so a shared cache cannot serve one site's answer to another.
        assert "origin" in response.headers["vary"].lower()


async def test_an_allowed_origin_gets_the_full_config(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    configured = await seed_bot(owner, config={"display_name": "Demo Tech"})
    for origin in ("https://example.com", "https://www.example.com"):
        body = (
            await api.get(f"/w/v1/config/{configured['site_key']}", headers={"Origin": origin})
        ).json()
        assert body["enabled"] is True
        assert body["display_name"] == "Demo Tech"


async def test_the_frames_own_requests_and_plain_clients_get_the_full_config(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    """No Origin header: a same-origin request from our own frame, or a
    non-browser client. Neither is a cross-site embed."""
    configured = await seed_bot(owner, config={"display_name": "Demo Tech"})
    body = (await api.get(f"/w/v1/config/{configured['site_key']}")).json()
    assert body["enabled"] is True and body["display_name"] == "Demo Tech"

    # And the dashboard's own origin, which frames the Preview tab.
    dash = (
        await api.get(
            f"/w/v1/config/{configured['site_key']}",
            headers={"Origin": get_settings().dashboard_origin},
        )
    ).json()
    assert dash["enabled"] is True


async def test_the_public_config_hides_a_disabled_bot(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    disabled = await seed_bot(owner, status="disabled")
    assert (await api.get(f"/w/v1/config/{disabled['site_key']}")).status_code == 404
