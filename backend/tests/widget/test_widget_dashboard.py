"""The dashboard's widget endpoints: settings, logo, install check."""

from __future__ import annotations

import io
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient
from PIL import Image
from sqlalchemy import select, text

from app.core.tenancy import tenant_session
from app.modules.tenants.models import Bot
from tests.widget.conftest import (
    ALLOWED_ORIGIN,
    seed_bot,
)

pytestmark = pytest.mark.db


def _settings_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "config": {
            "display_name": "Demo Tech",
            "primary_colour": "#1d4ed8",
            "position": "bottom-right",
            "welcome_message": "Hello!",
            "suggested_questions": ["What are the fees?"],
            "lead_form": {
                "enabled": True,
                "fields": ["name", "phone", "email"],
                "consent_text": "",
            },
        },
        "allowed_domains": ["https://example.com"],
        "status": "draft",
    }
    body.update(overrides)
    return body


async def _put(api: AsyncClient, headers: dict[str, str], bot_id: Any, body: dict[str, Any]) -> Any:
    return await api.put(f"/api/v1/bots/{bot_id}/widget", json=body, headers=headers)


async def _verify_email(owner: dict[str, Any]) -> None:
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        await session.execute(
            text("UPDATE app_users SET email_verified_at = now() WHERE id = :u"),
            {"u": owner["user_id"]},
        )


# --- reading and writing the settings -------------------------------------------------


async def test_the_settings_include_the_snippet_with_the_real_site_key(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    body = (await api.get(f"/api/v1/bots/{bot['bot_id']}/widget", headers=origin_headers)).json()

    assert body["site_key"] == bot["site_key"]
    assert f'data-site-key="{bot["site_key"]}"' in body["snippet"]
    assert "/w/loader.js" in body["snippet"]
    assert body["snippet"].startswith("<script ") and body["snippet"].endswith("></script>")
    assert "async" in body["snippet"]
    assert "may contact me about admissions" in body["default_consent_text"]


async def test_domains_are_normalised_on_save(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    response = await _put(
        api,
        origin_headers,
        bot["bot_id"],
        _settings_body(
            allowed_domains=["Example.COM", " https://www.example.com/ ", "*.institute.in"]
        ),
    )
    assert response.status_code == 200
    assert response.json()["allowed_domains"] == [
        "https://example.com",
        "https://www.example.com",
        "https://*.institute.in",
    ]
    async with tenant_session(bot["tenant_id"]) as session:
        stored = await session.scalar(select(Bot.allowed_domains))
    assert stored == response.json()["allowed_domains"]


@pytest.mark.parametrize(
    "entry", ["http://example.com", "https://example.com/page", "203.0.113.5", "ftp://x.com"]
)
async def test_an_unusable_domain_is_refused_with_an_explanation(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any], entry: str
) -> None:
    response = await _put(
        api, origin_headers, bot["bot_id"], _settings_body(allowed_domains=[entry])
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_domain"
    assert response.json()["error"]["message"]


@pytest.mark.parametrize(
    "config",
    [
        {"primary_colour": "red"},
        {"primary_colour": "#12345"},
        {"primary_colour": "url(javascript:alert(1))"},
        {"suggested_questions": ["a", "b", "c", "d", "e"]},
        {"suggested_questions": ["x" * 121]},
        {"position": "top-left"},
        {"logo_url": "https://tracker.example/pixel.gif"},
        {"welcome_message": "x" * 301},
    ],
)
async def test_invalid_settings_are_refused(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any], config: dict[str, Any]
) -> None:
    body = _settings_body()
    body["config"] = {**body["config"], **config}
    assert (await _put(api, origin_headers, bot["bot_id"], body)).status_code == 422


async def test_saving_keeps_settings_the_form_does_not_own(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """fallback_message and tone are read by the answer pipeline, not edited here,
    and must survive a save."""
    configured = await seed_bot(
        owner, config={"fallback_message": "Please call us.", "tone": "formal"}
    )
    await _put(api, origin_headers, configured["bot_id"], _settings_body())
    async with tenant_session(configured["tenant_id"]) as session:
        stored = await session.scalar(select(Bot.config))
    assert stored["fallback_message"] == "Please call us."
    assert stored["tone"] == "formal"
    assert stored["display_name"] == "Demo Tech"


async def test_a_viewer_cannot_change_the_settings_but_can_read_them(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any], bot: dict[str, Any]
) -> None:
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        await session.execute(
            text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :t"),
            {"t": owner["tenant_id"]},
        )
    assert (
        await api.get(f"/api/v1/bots/{bot['bot_id']}/widget", headers=origin_headers)
    ).status_code == 200
    assert (await _put(api, origin_headers, bot["bot_id"], _settings_body())).status_code == 403
    upload = await api.post(
        f"/api/v1/bots/{bot['bot_id']}/widget/logo",
        files={"file": ("l.png", b"x", "image/png")},
        headers=origin_headers,
    )
    assert upload.status_code == 403


async def test_another_tenants_bot_is_a_404(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    from uuid import uuid4

    assert (
        await api.get(f"/api/v1/bots/{uuid4()}/widget", headers=origin_headers)
    ).status_code == 404
    assert (await _put(api, origin_headers, uuid4(), _settings_body())).status_code == 404


# --- going live ------------------------------------------------------------------------------


async def test_going_live_needs_a_verified_email(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A public chat that spends the tenant's quota is the abuse path."""
    configured = await seed_bot(owner, status="draft")
    response = await _put(api, origin_headers, configured["bot_id"], _settings_body(status="live"))

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "email_not_verified"
    assert "verify your email" in error["message"].lower()

    async with tenant_session(configured["tenant_id"]) as session:
        assert await session.scalar(select(Bot.status)) == "draft", "it must not go live anyway"


async def test_going_live_needs_an_indexed_document(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """A bot with no knowledge answers every question with "I don't have that
    information", which is worse than not being there."""
    await _verify_email(owner)
    empty = await seed_bot(owner, status="draft", with_chunk=False)

    response = await _put(api, origin_headers, empty["bot_id"], _settings_body(status="live"))
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "no_documents"


async def test_a_disabled_document_does_not_count_as_knowledge(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    await _verify_email(owner)
    configured = await seed_bot(owner, status="draft")
    async with tenant_session(configured["tenant_id"]) as session:
        await session.execute(text("UPDATE documents SET enabled = false"))

    response = await _put(api, origin_headers, configured["bot_id"], _settings_body(status="live"))
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "no_documents"


async def test_going_live_needs_at_least_one_allowed_domain(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    await _verify_email(owner)
    configured = await seed_bot(owner, status="draft")
    response = await _put(
        api, origin_headers, configured["bot_id"], _settings_body(status="live", allowed_domains=[])
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "no_allowed_domains"


async def test_a_ready_bot_goes_live_and_then_accepts_sessions(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    await _verify_email(owner)
    configured = await seed_bot(owner, status="draft")

    saved = await _put(api, origin_headers, configured["bot_id"], _settings_body(status="live"))
    assert saved.status_code == 200
    assert saved.json()["status"] == "live"

    session = await api.post(
        "/w/v1/session",
        json={"site_key": configured["site_key"]},
        headers={"Origin": ALLOWED_ORIGIN},
    )
    assert session.status_code == 200


async def test_saving_an_already_live_bot_does_not_recheck_the_preconditions(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """Editing the welcome message of a published bot must not be blocked because
    someone later unverified an email."""
    live = await seed_bot(owner, status="live")
    response = await _put(api, origin_headers, live["bot_id"], _settings_body(status="live"))
    assert response.status_code == 200


async def test_taking_a_bot_back_to_draft_stops_new_sessions(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    live = await seed_bot(owner, status="live")
    await _put(api, origin_headers, live["bot_id"], _settings_body(status="draft"))
    refused = await api.post(
        "/w/v1/session", json={"site_key": live["site_key"]}, headers={"Origin": ALLOWED_ORIGIN}
    )
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "bot_not_live"


# --- the logo ------------------------------------------------------------------------------------


def _png(size: tuple[int, int] = (64, 64), with_exif: bool = False) -> bytes:
    image = Image.new("RGB", size, (200, 30, 30))
    buffer = io.BytesIO()
    if with_exif:
        exif = Image.Exif()
        exif[0x010E] = "SECRET-GPS-LOCATION-DATA"
        image.save(buffer, format="PNG", exif=exif)
    else:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


async def _upload(
    api: AsyncClient, headers: dict[str, str], bot_id: Any, data: bytes, name: str, mime: str
) -> Any:
    return await api.post(
        f"/api/v1/bots/{bot_id}/widget/logo",
        files={"file": (name, data, mime)},
        headers=headers,
    )


async def test_a_logo_is_re_encoded_stored_and_served_publicly(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    response = await _upload(
        api, origin_headers, bot["bot_id"], _png((600, 400)), "logo.png", "image/png"
    )
    assert response.status_code == 200
    path = response.json()["logo_url"]
    assert path.startswith("/w/v1/assets/") and path.endswith(".png")

    served = await api.get(path)
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/png"
    assert served.headers["x-content-type-options"] == "nosniff"
    image = Image.open(io.BytesIO(served.content))
    assert max(image.size) <= 256, "downscaled to a launcher-sized image"

    # Recorded on the bot, so the public config now returns it.
    config = (await api.get(f"/w/v1/config/{bot['site_key']}")).json()
    assert config["logo_url"] == path


async def test_uploading_a_logo_strips_embedded_metadata(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    """Customers upload logos exported from phones and design tools, and those
    carry GPS and authoring data that has no business on a public website."""
    original = _png(with_exif=True)
    assert b"SECRET-GPS-LOCATION-DATA" in original, "the fixture must actually carry metadata"

    path = (
        await _upload(api, origin_headers, bot["bot_id"], original, "logo.png", "image/png")
    ).json()["logo_url"]
    served = (await api.get(path)).content

    assert b"SECRET-GPS-LOCATION-DATA" not in served
    assert not dict(Image.open(io.BytesIO(served)).getexif())


@pytest.mark.parametrize(
    ("payload", "name", "mime"),
    [
        (b"<html><script>alert(1)</script></html>", "logo.png", "image/png"),
        (
            b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>",
            "logo.svg",
            "image/svg+xml",
        ),
        (b"GIF89a\x01\x00\x01\x00\x00\x00\x00;", "logo.gif", "image/gif"),
        (b"not an image at all", "logo.jpg", "image/jpeg"),
        (b"", "logo.png", "image/png"),
    ],
)
async def test_something_that_is_not_a_supported_image_is_refused(
    api: AsyncClient,
    origin_headers: dict[str, str],
    bot: dict[str, Any],
    payload: bytes,
    name: str,
    mime: str,
) -> None:
    """Judged by what the bytes ARE, never by the filename or the declared type."""
    response = await _upload(api, origin_headers, bot["bot_id"], payload, name, mime)
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "logo_format"


async def test_an_oversize_logo_is_refused(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    response = await _upload(
        api,
        origin_headers,
        bot["bot_id"],
        b"\x89PNG" + b"0" * (500 * 1024 + 10),
        "big.png",
        "image/png",
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "logo_too_large"


async def test_an_image_declaring_an_enormous_canvas_is_refused_before_decoding(
    api: AsyncClient, origin_headers: dict[str, str], bot: dict[str, Any]
) -> None:
    """A small file can declare a huge canvas and allocate gigabytes on decode."""
    response = await _upload(
        api, origin_headers, bot["bot_id"], _png((6000, 6000)), "huge.png", "image/png"
    )
    assert response.status_code in (413, 422)


@pytest.mark.parametrize(
    "name", ["../../etc/passwd", "..%2f..%2fetc%2fpasswd", "x.png", "a" * 32 + ".png", "ABC.png"]
)
async def test_the_asset_route_serves_only_generated_names(api: AsyncClient, name: str) -> None:
    assert (await api.get(f"/w/v1/assets/{name}")).status_code == 404


async def test_a_missing_but_well_formed_asset_is_a_404(api: AsyncClient) -> None:
    assert (await api.get(f"/w/v1/assets/{'0' * 32}.png")).status_code == 404


# --- the install check ---------------------------------------------------------------


async def test_the_install_check_shows_when_each_address_last_created_a_session(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    configured = await seed_bot(owner, domains=["https://example.com", "https://www.other.in"])
    before = (
        await api.get(f"/api/v1/bots/{configured['bot_id']}/widget/install", headers=origin_headers)
    ).json()
    assert {entry["origin"] for entry in before} == {"https://example.com", "https://www.other.in"}
    assert all(entry["last_seen_at"] is None for entry in before)

    await api.post(
        "/w/v1/session",
        json={"site_key": configured["site_key"]},
        headers={"Origin": ALLOWED_ORIGIN},
    )

    after = {
        entry["origin"]: entry["last_seen_at"]
        for entry in (
            await api.get(
                f"/api/v1/bots/{configured['bot_id']}/widget/install", headers=origin_headers
            )
        ).json()
    }
    assert after["https://example.com"] is not None
    assert after["https://www.other.in"] is None, "the address they forgot is still listed"


async def test_install_events_are_written_at_most_once_an_hour_per_origin(
    api: AsyncClient, bot: dict[str, Any]
) -> None:
    for _ in range(5):
        await api.post(
            "/w/v1/session",
            json={"site_key": bot["site_key"]},
            headers={"Origin": ALLOWED_ORIGIN},
        )
    async with tenant_session(bot["tenant_id"]) as session:
        count = await session.scalar(text("SELECT count(*) FROM widget_session_events"))
    assert count == 1
