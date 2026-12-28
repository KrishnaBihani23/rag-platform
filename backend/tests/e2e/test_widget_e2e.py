"""Test group 10: the widget, end to end, in a real browser.

Two scenarios, because they are the two things that must be true of a widget that
runs on strangers' websites:

  1. On a site the institute has allowed, a visitor can open the chat, get a
     streamed answer with a citation, rate it, leave their details, and the
     institute sees the lead in its dashboard.
  2. On a site that copied the snippet but is NOT allowed, the host page sees
     nothing at all - no chat, and no errors in its console.

HOW IT IS WIRED. A real browser needs real origins, so this drives the compose
stack: the demo customer site (:8081 allowed, :8082 not), the API and the
dashboard. The browser runs in the crawler image (the only one with Chromium) and
`--host-resolver-rules` maps `localhost` to the host, so the page at
http://localhost:8081 reaches the services Docker publishes on the host exactly as
a visitor's browser would.

The API must be running with the fake models, or this is slow and spends money:

    docker compose -f docker-compose.yml -f docker-compose.e2e.yml up -d --force-recreate api

Excluded from the default run (needs the whole stack and a browser). Run with
`-m e2e`; see `make test-e2e`.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

pytestmark = pytest.mark.e2e

# Where the BROWSER reaches things (mapped to the host by the resolver rule).
CUSTOMER_SITE_ALLOWED = os.environ.get("E2E_SITE_ALLOWED", "http://localhost:8081/")
CUSTOMER_SITE_FOREIGN = os.environ.get("E2E_SITE_FOREIGN", "http://localhost:8082/")
DASHBOARD = os.environ.get("E2E_DASHBOARD", "http://localhost:5173")
# Where the TEST PROCESS reaches the API (inside the compose network).
API = os.environ.get("E2E_API", "http://api:8000")

OWNER_EMAIL = os.environ.get("DEMO_EMAIL", "owner@demotechacademy.example")
OWNER_PASSWORD = os.environ.get("DEMO_PASSWORD", "demo-password-9f3k")
DASHBOARD_ORIGIN = "http://localhost:5173"

FRAME_ID = "#rag-widget-frame"


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    from playwright.sync_api import sync_playwright

    try:
        playwright = sync_playwright().start()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Playwright is not available in this image: {exc}")

    try:
        launched = playwright.chromium.launch(
            args=[
                "--no-sandbox",
                # Maps `localhost` to the Docker host, so the page loaded from
                # http://localhost:8081 can reach the ports Docker publishes.
                "--host-resolver-rules=MAP localhost host.docker.internal",
            ]
        )
    except Exception as exc:  # noqa: BLE001
        playwright.stop()
        pytest.skip(f"Chromium is not available in this image: {exc}")

    yield launched
    launched.close()
    playwright.stop()


@pytest.fixture(scope="module", autouse=True)
def stack_is_up_and_published() -> None:
    """Fails fast, with an explanation, if the stack is not in the state the
    tests need - an obscure timeout from deep inside the browser is a worse way
    to find out the API is down."""
    try:
        health = httpx.get(f"{API}/api/v1/health", timeout=10)
    except httpx.HTTPError as exc:
        pytest.skip(f"the API is not reachable at {API}: {exc}")
    assert health.status_code == 200

    with httpx.Client(timeout=30) as client:
        login = client.post(
            f"{API}/api/v1/auth/login",
            json={"email": OWNER_EMAIL, "password": OWNER_PASSWORD},
            headers={"Origin": DASHBOARD_ORIGIN},
        )
        if login.status_code != 200:
            pytest.skip("the demo account does not exist; run `make demo-load` first")
        bot = client.get(f"{API}/api/v1/bots").json()[0]
        settings = client.get(f"{API}/api/v1/bots/{bot['id']}/widget").json()

    if settings["status"] != "live" or "http://localhost:8081" not in settings["allowed_domains"]:
        pytest.skip("the demo bot is not live on http://localhost:8081; run `make demo-load`")


class PageWatcher:
    """Records what a page would show a developer in their devtools."""

    def __init__(self, page: Any) -> None:
        self.console: list[str] = []
        self.page_errors: list[str] = []
        self.requests: list[str] = []
        self.failed: list[str] = []
        page.on("console", lambda m: self.console.append(f"{m.type}: {m.text}"))
        page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        page.on("request", lambda r: self.requests.append(r.url))
        page.on("requestfailed", lambda r: self.failed.append(r.url))
        page.on(
            "response",
            lambda r: self.failed.append(f"{r.status} {r.url}") if r.status >= 400 else None,
        )


# --- scenario 1 ------------------------------------------------------------------------


def test_a_visitor_can_chat_rate_and_leave_a_lead_which_the_institute_then_sees(
    browser: Any,
) -> None:
    from playwright.sync_api import expect

    lead_name = f"E2E Visitor {uuid.uuid4().hex[:6]}"
    question = "What is the fee for Full Stack Java?"

    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    watcher = PageWatcher(page)

    try:
        # --- the customer's page, with the pasted snippet -------------------
        page.goto(CUSTOMER_SITE_ALLOWED)
        page.wait_for_selector(FRAME_ID, timeout=20_000)
        # Exactly ONE iframe was added, and it is the only thing the loader put
        # on the page.
        assert page.locator("iframe").count() == 1

        widget = page.frame_locator(FRAME_ID)

        # --- open the bubble --------------------------------------------------
        launcher = widget.get_by_role("button", name=re.compile("chat", re.I)).first
        launcher.click(timeout=20_000)
        panel = widget.get_by_role("dialog")
        expect(panel).to_be_visible(timeout=10_000)
        # The welcome message and a suggested question chip.
        expect(panel.get_by_text(re.compile("Hello!"))).to_be_visible()
        expect(panel.get_by_role("button", name=question)).to_be_visible()

        # --- ask, and watch it stream ---------------------------------------------
        box = panel.get_by_label(re.compile("Ask about", re.I))
        # The composer waits for the session token the loader hands down.
        expect(box).to_be_enabled(timeout=20_000)
        box.fill(question)
        panel.get_by_role("button", name="Send message").click()

        # A citation card appears with the answer: that is only possible once the
        # final event has replaced the streamed text.
        citations = panel.locator(".rw-citation")
        expect(citations.first).to_be_visible(timeout=60_000)
        expect(panel.locator(".rw-answer").last).not_to_be_empty()

        # --- rate the answer ---------------------------------------------------------
        thumbs_up = panel.get_by_role("button", name="This was helpful")
        thumbs_up.click()
        expect(thumbs_up).to_have_attribute("aria-pressed", "true")

        # --- talk to a counsellor ------------------------------------------------------
        panel.get_by_role("button", name="Talk to a counsellor").first.click()
        panel.get_by_label("Your name").fill(lead_name)
        panel.get_by_label("Mobile number").fill("98765 43210")
        # The submit button refuses without consent - tick the box.
        panel.get_by_role("button", name="Send my details").click()
        expect(panel.get_by_text(re.compile("tick the box", re.I))).to_be_visible()
        panel.get_by_role("checkbox").check()
        panel.get_by_role("button", name="Send my details").click()
        expect(panel.get_by_text(re.compile("will contact you shortly", re.I))).to_be_visible(
            timeout=15_000
        )

        # --- the host page saw nothing wrong -------------------------------------------
        errors = [m for m in watcher.console if m.startswith(("error", "warning"))]
        assert errors == [], f"the widget put errors in the host page's console: {errors}"
        assert watcher.page_errors == []
    finally:
        context.close()

    # --- the institute's side -------------------------------------------------------------
    try:
        dash_context = browser.new_context(viewport={"width": 1280, "height": 900})
        dashboard = dash_context.new_page()
        dashboard.goto(f"{DASHBOARD}/login")
        dashboard.get_by_label("Email").fill(OWNER_EMAIL)
        dashboard.get_by_label("Password").fill(OWNER_PASSWORD)
        dashboard.get_by_role("button", name=re.compile("sign in|log in", re.I)).click()
        dashboard.wait_for_url(re.compile(rf"{re.escape(DASHBOARD)}/?$"), timeout=20_000)

        dashboard.get_by_role("link", name="Leads").click()
        row = dashboard.get_by_role("row", name=re.compile(lead_name))
        expect(row).to_be_visible(timeout=15_000)
        # What the person asked before leaving their details is shown with them.
        expect(row).to_contain_text(question)
        # The owner sees the full number; it is stored as bare digits.
        expect(row).to_contain_text("9876543210")
        dash_context.close()
    finally:
        _delete_lead(lead_name)


def _delete_lead(name: str) -> None:
    """Removes the e2e lead from the demo database, so repeated runs do not pile
    up fake enquiries in the demo institute's Leads page."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from uuid import UUID

    from sqlalchemy import delete

    from app.core.db import async_session_factory
    from app.core.tenancy import tenant_session
    from app.modules.widget.models import Lead

    with httpx.Client(timeout=30) as client:
        client.post(
            f"{API}/api/v1/auth/login",
            json={"email": OWNER_EMAIL, "password": OWNER_PASSWORD},
            headers={"Origin": DASHBOARD_ORIGIN},
        )
        tenant_id = client.get(f"{API}/api/v1/auth/me").json()["active_tenant"]["id"]

    async def run() -> None:
        async with tenant_session(UUID(tenant_id), session_factory=async_session_factory) as s:
            await s.execute(delete(Lead).where(Lead.name == name))

    # Playwright's sync API leaves an event loop running in this thread, so the
    # cleanup gets a thread (and loop) of its own.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, run()).result(timeout=30)


# --- scenario 2 ------------------------------------------------------------------------


def test_the_same_snippet_on_a_site_that_is_not_allowed_shows_nothing(browser: Any) -> None:
    """A site that copied the snippet but is not on the allowlist.

    The host page must see: no chat, no iframe, and - the part that is easy to
    get wrong - nothing in its own console. A refused session is a 403, which the
    browser prints to the page's console whatever the script does with it, so the
    loader has to stop BEFORE any request that would fail.
    """
    context = browser.new_context()
    page = context.new_page()
    watcher = PageWatcher(page)

    try:
        page.goto(CUSTOMER_SITE_FOREIGN)
        # Long enough for the loader to have fetched its config and decided.
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(3_000)

        assert page.locator(FRAME_ID).count() == 0, "a chat appeared on a site that is not allowed"
        assert page.locator("iframe").count() == 0, "the loader added something to the page"

        # No session was ever attempted: the config said "not enabled" first.
        assert not [u for u in watcher.requests if "/w/v1/session" in u]
        assert not [u for u in watcher.requests if "/w/frame/" in u]

        # The host page's developer saw nothing.
        assert watcher.console == [], f"console output on the host page: {watcher.console}"
        assert watcher.page_errors == []
        assert watcher.failed == [], f"failed requests visible to the host page: {watcher.failed}"
    finally:
        context.close()


def test_the_foreign_site_was_never_told_anything_about_the_institute(browser: Any) -> None:
    """What the loader was handed on the foreign origin."""
    context = browser.new_context()
    page = context.new_page()
    bodies: list[str] = []
    page.on(
        "response",
        lambda r: bodies.append(r.text()) if "/w/v1/config/" in r.url and r.ok else None,
    )
    try:
        page.goto(CUSTOMER_SITE_FOREIGN)
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(2_000)
    finally:
        context.close()

    assert bodies, "the loader never asked for its config"
    assert all('"enabled":false' in b.replace(" ", "") for b in bodies)
    assert not any("Demo Tech" in b or "welcome" in b.lower() for b in bodies)
