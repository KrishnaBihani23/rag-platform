"""Test groups 3 and 4: discovery, filtering and fetching, against the local site."""

from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.modules.ingestion.crawler.crawl import crawl_site
from app.modules.ingestion.crawler.robots import load_robots
from app.modules.ingestion.crawler.safe_fetch import FetchError, build_client, fetch
from app.modules.ingestion.crawler.sitemap import discover_sitemap_entries
from app.modules.ingestion.crawler.urls import CrawlScope, normalize_url, registrable_domain
from tests.crawler.site import LocalSite


async def _crawl(site: LocalSite, max_pages: int = 20, **scope_kwargs: object):  # type: ignore[no-untyped-def]
    scope = CrawlScope(start_url=site.base_url + "/", **scope_kwargs)  # type: ignore[arg-type]
    return await crawl_site(scope, max_pages, settings=get_settings())


def _by_url(outcome, suffix: str):  # type: ignore[no-untyped-def]
    return next((p for p in outcome.pages if p.url.endswith(suffix)), None)


# --- URL normalisation (pure) -----------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTP://Example.COM/a", "http://example.com/a"),
        ("http://example.com:80/a", "http://example.com/a"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("http://example.com/a#section", "http://example.com/a"),
        ("http://example.com/a?utm_source=x&b=2", "http://example.com/a?b=2"),
        ("http://example.com/a?gclid=1&fbclid=2&ref=3", "http://example.com/a"),
        ("http://example.com/a?mc_cid=1&utm_medium=e", "http://example.com/a"),
        ("http://example.com/a?b=2&a=1", "http://example.com/a?a=1&b=2"),
        ("http://example.com/a/../b", "http://example.com/b"),
        ("http://example.com./a", "http://example.com/a"),
    ],
)
def test_url_normalisation(raw: str, expected: str) -> None:
    assert normalize_url(raw) == expected


def test_relative_links_resolve_against_the_page() -> None:
    assert normalize_url("../fees", base="http://example.com/courses/java/") == (
        "http://example.com/courses/fees"
    )


@pytest.mark.parametrize(
    ("url", "domain"),
    [
        ("http://www.example.com/a", "example.com"),
        ("http://blog.example.com/a", "example.com"),
        ("http://example.co.uk/a", "example.co.uk"),
        ("http://sub.example.co.uk/a", "example.co.uk"),
    ],
)
def test_registrable_domain_uses_the_bundled_suffix_list(url: str, domain: str) -> None:
    """A multi-part suffix like co.uk is the case a naive "last two labels" rule
    gets wrong, and getting it wrong merges two unrelated customers' sites."""
    assert registrable_domain(url) == domain


def test_www_and_bare_domain_are_one_site() -> None:
    scope = CrawlScope(start_url="https://www.example.com/")
    assert scope.is_same_site("https://example.com/courses")
    assert scope.is_same_site("https://www.example.com/fees")
    assert not scope.is_same_site("https://blog.example.com/post")
    assert not scope.is_same_site("https://other.com/")


def test_subdomains_are_included_only_when_asked() -> None:
    scope = CrawlScope(start_url="https://example.com/", include_subdomains=True)
    assert scope.is_same_site("https://blog.example.com/post")
    assert not scope.is_same_site("https://example.net/post")


# --- robots.txt ----------------------------------------------------------


async def test_robots_disallow_and_sitemap_are_parsed(site: LocalSite) -> None:
    client = build_client(get_settings())
    try:
        policy = await load_robots(client, site.base_url + "/", get_settings())
    finally:
        await client.aclose()

    assert policy.can_fetch(site.base_url + "/courses")
    assert not policy.can_fetch(site.base_url + "/private-area")
    assert any(url.endswith("/sitemap.xml") for url in policy.sitemap_urls)


async def test_a_disallowed_page_is_recorded_as_blocked(site: LocalSite) -> None:
    outcome = await _crawl(site)
    page = _by_url(outcome, "/private-area")
    assert page is not None, "the sitemap lists it, so it must appear in the ledger"
    assert page.status == "blocked"
    assert page.reason == "robots_disallowed"
    # And it was never actually requested.
    assert site.hits("/private-area") == 0


# --- sitemaps -------------------------------------------------------------


async def test_sitemap_index_and_gzipped_child_are_parsed(site: LocalSite) -> None:
    client = build_client(get_settings())
    try:
        entries = await discover_sitemap_entries(
            client, site.base_url + "/", [site.base_url + "/sitemap.xml"], get_settings()
        )
    finally:
        await client.aclose()

    urls = {entry.url for entry in entries}
    assert site.base_url + "/courses" in urls
    # From the gzipped child sitemap.
    assert site.base_url + "/contact" in urls
    assert site.base_url + "/flaky" in urls

    lastmods = {entry.url: entry.lastmod for entry in entries}
    assert lastmods[site.base_url + "/courses"] == "2026-12-01"
    assert lastmods[site.base_url + "/contact"] == "2026-10-15"


async def test_sitemap_lastmod_is_stored_on_the_page(site: LocalSite) -> None:
    outcome = await _crawl(site)
    page = _by_url(outcome, "/courses")
    assert page is not None and page.sitemap_lastmod == "2026-12-01"


async def test_bfs_is_used_when_there_is_no_sitemap(
    site: LocalSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With discovery disabled, the crawler must still find pages by following
    links from the start URL."""
    from app.modules.ingestion.crawler import crawl as crawl_module

    async def no_sitemaps(*args: object, **kwargs: object) -> list[object]:
        return []

    monkeypatch.setattr(crawl_module, "discover_sitemap_entries", no_sitemaps)

    outcome = await _crawl(site)
    fetched = {p.url for p in outcome.pages if p.status == "fetched"}
    assert site.base_url + "/" in fetched
    # Reached only by following a link from the home page.
    assert site.base_url + "/courses" in fetched
    assert site.base_url + "/fees" in fetched


# --- filtering and traps --------------------------------------------------


async def test_tracking_parameter_variants_are_not_crawled_twice(site: LocalSite) -> None:
    outcome = await _crawl(site)
    courses = [p for p in outcome.pages if p.url.rstrip("/").endswith("/courses")]
    assert len(courses) == 1, [p.url for p in courses]
    # The utm link on the page normalises to the same URL, so it is never refetched.
    assert site.hits("/courses") == 1


async def test_the_calendar_trap_is_skipped(site: LocalSite) -> None:
    outcome = await _crawl(site)
    events = [p for p in outcome.pages if "/events/" in p.url]
    assert events, "the link exists, so the trap should be recorded"
    assert all(page.status == "skipped" for page in events)
    assert all(page.reason == "crawl_trap" for page in events)
    assert site.hits("/events/2027/03/14") == 0


async def test_non_html_and_binary_links_are_filtered(site: LocalSite) -> None:
    outcome = await _crawl(site)
    data = _by_url(outcome, "/data.json")
    assert data is not None and data.status == "skipped" and data.reason == "filtered"


async def test_include_and_exclude_patterns_are_applied(site: LocalSite) -> None:
    outcome = await _crawl(site, include_patterns=["/courses*", "/"])
    statuses = {p.url: (p.status, p.reason) for p in outcome.pages}
    fees = next((v for k, v in statuses.items() if k.endswith("/fees")), None)
    assert fees is not None and fees[1] == "not_included_by_pattern"

    outcome = await _crawl(site, exclude_patterns=["/fees*"])
    statuses = {p.url: (p.status, p.reason) for p in outcome.pages}
    fees = next((v for k, v in statuses.items() if k.endswith("/fees")), None)
    assert fees is not None and fees[1] == "excluded_by_pattern"


async def test_max_pages_is_never_exceeded(site: LocalSite) -> None:
    outcome = await _crawl(site, max_pages=2)
    indexed = [p for p in outcome.pages if p.status == "fetched"]
    assert len(indexed) <= 2, [p.url for p in indexed]


# --- fetching ---------------------------------------------------------------


async def test_a_500_then_200_page_is_retried(site: LocalSite) -> None:
    outcome = await _crawl(site)
    flaky = _by_url(outcome, "/flaky")
    assert flaky is not None, "the gzipped sitemap lists /flaky"
    assert flaky.status == "fetched", f"{flaky.status}/{flaky.reason}"
    assert site.hits("/flaky") >= 2, "it should have been requested again after the 500"


async def test_a_429_waits_for_retry_after(site: LocalSite) -> None:
    client = build_client(get_settings())
    try:
        result = await fetch(client, site.base_url + "/throttled", settings=get_settings())
    finally:
        await client.aclose()
    # fetch() itself does not retry; the crawl loop does. What matters here is that
    # the header is surfaced rather than swallowed.
    assert result.status_code == 429
    assert result.headers["retry-after"] == "1"


async def test_an_oversized_body_is_reported_as_too_large(site: LocalSite) -> None:
    client = build_client(get_settings())
    try:
        result = await fetch(client, site.base_url + "/huge", settings=get_settings())
    finally:
        await client.aclose()
    assert result.truncated is True
    assert len(result.content) <= get_settings().crawler_max_body_bytes


async def test_a_non_html_url_is_rejected_by_content_type(site: LocalSite) -> None:
    client = build_client(get_settings())
    try:
        with pytest.raises(FetchError) as caught:
            await fetch(client, site.base_url + "/data.json", settings=get_settings())
    finally:
        await client.aclose()
    assert caught.value.reason == "not_html"


async def test_an_offsite_redirect_is_skipped(site: LocalSite) -> None:
    scope = CrawlScope(start_url=site.base_url + "/")
    client = build_client(get_settings())
    try:
        with pytest.raises(FetchError) as caught:
            await fetch(
                client,
                site.base_url + "/offsite",
                settings=get_settings(),
                same_site_check=scope.is_same_site,
            )
    finally:
        await client.aclose()
    assert caught.value.reason == "offsite_redirect"


async def test_a_same_site_redirect_is_followed(site: LocalSite) -> None:
    scope = CrawlScope(start_url=site.base_url + "/")
    client = build_client(get_settings())
    try:
        result = await fetch(
            client,
            site.base_url + "/redirect-ok",
            settings=get_settings(),
            same_site_check=scope.is_same_site,
        )
    finally:
        await client.aclose()
    assert result.status_code == 200
    assert result.url.endswith("/courses")
    assert result.redirect_chain


async def test_a_cloudflare_style_challenge_is_recorded_as_blocked(site: LocalSite) -> None:
    from app.modules.ingestion.crawler.crawl import _is_challenge

    client = build_client(get_settings())
    try:
        result = await fetch(
            client,
            site.base_url + "/challenge",
            settings=get_settings(),
            allowed_content_types=None,
        )
    finally:
        await client.aclose()

    assert result.status_code == 503
    assert _is_challenge(result) is True
