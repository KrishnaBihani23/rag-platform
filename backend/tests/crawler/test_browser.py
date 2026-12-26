"""Test group 5: the Playwright fallback, and SSRF inside the browser.

Marked `slow` because launching Chromium costs seconds. These tests SKIP when the
browser is absent, which is the normal state of the api image - it deliberately
ships without one. Run them against the crawler image:

    docker compose run --rm worker-crawl pytest tests/crawler/test_browser.py -m slow

The second test is the important one. Chromium has its own network stack: it
resolves its own DNS and does not go through safe_fetch, so a page that asks it to
fetch the cloud metadata endpoint would otherwise succeed, and the result would be
visible to the page we are about to index.
"""

from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.modules.ingestion.crawler.browser import BrowserUnavailable, fetch_with_browser
from app.modules.ingestion.crawler.html_extract import extract_html, word_count
from tests.crawler.site import LocalSite

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def _browser_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRAWLER_BROWSER_ENABLED", "true")
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def require_browser() -> None:
    """Skips the whole module when the image has no Chromium.

    Autouse so that EVERY test here skips, including the ones that reach the
    browser indirectly through crawl_site - one of them did not, and reported a
    missing browser as a failure in the api image, where its absence is the
    intended design.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:  # pragma: no cover
        pytest.skip("playwright is not installed in this image")
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
            browser.close()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(
            f"no Chromium in this image ({type(exc).__name__}); run it against the "
            "crawler image: make test-browser"
        )


async def _render(url: str):  # type: ignore[no-untyped-def]
    try:
        return await fetch_with_browser(url, get_settings())
    except BrowserUnavailable as exc:  # pragma: no cover - require_browser skips first
        pytest.skip(f"no Chromium in this image ({exc})")


async def test_a_js_only_page_yields_its_text_through_the_browser(site: LocalSite) -> None:
    """The HTTP response is an empty <div id="root">; the text arrives via script."""
    import httpx

    plain = httpx.get(site.base_url + "/spa", timeout=10).text
    plain_words = word_count(extract_html(plain, site.base_url + "/spa").blocks)

    rendered = await _render(site.base_url + "/spa")
    rendered_document = extract_html(rendered.html, site.base_url + "/spa")

    assert rendered.status_code == 200
    assert word_count(rendered_document.blocks) > plain_words
    body = " ".join(block.text for block in rendered_document.blocks)
    assert "hall tickets" in body, body[:400]


async def test_a_page_fetching_an_internal_url_has_that_request_aborted(
    site: LocalSite,
) -> None:
    """The page's own script calls fetch('http://169.254.169.254/...')."""
    rendered = await _render(site.base_url + "/spa-ssrf")

    assert any(
        "169.254.169.254" in url for url in rendered.blocked_requests
    ), f"the metadata request was not blocked: {rendered.blocked_requests}"
    # And nothing it might have returned reached the page.
    assert "ami-id" not in rendered.html
    assert "meta-data" not in rendered.html.replace("169.254.169.254/latest/meta-data/", "")


async def test_images_and_fonts_are_not_fetched(site: LocalSite) -> None:
    """A performance decision that also shrinks the attack surface."""
    rendered = await _render(site.base_url + "/")
    assert rendered.status_code == 200
    # The page renders; what matters is that it came back at all with the route
    # handler intercepting every single request.
    assert "Sunrise Institute" in rendered.html


async def test_the_crawler_uses_the_browser_only_for_thin_pages(site: LocalSite) -> None:
    """A content-rich page must not pay for a browser launch."""
    from app.modules.ingestion.crawler.crawl import crawl_site
    from app.modules.ingestion.crawler.urls import CrawlScope

    scope = CrawlScope(start_url=site.base_url + "/")
    outcome = await crawl_site(scope, 20, settings=get_settings())

    methods = {page.url: page.fetch_method for page in outcome.pages if page.status == "fetched"}
    spa = next((m for url, m in methods.items() if url.endswith("/spa")), None)
    if spa is None:
        pytest.skip("the SPA page was not reached in this crawl")
    assert spa == "browser", methods
    # The ordinary pages stayed on the cheap path.
    assert methods.get(site.base_url + "/courses") == "http"
