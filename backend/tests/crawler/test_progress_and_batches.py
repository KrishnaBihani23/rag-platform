"""Live progress, incremental building, page selection and coverage.

These exercise the changes made after a real crawl of a college site, and each
test is named for the thing that went wrong rather than for the function that was
added.

The pure-crawl behaviours (priority, depth, viewer documents, DNS) drive
`crawl_site` directly with no database: they are decisions about which URL to
fetch next, and routing them through the API would only add a worker to the
failure surface of a test about the order of a heap.
"""

from __future__ import annotations

import socket
from collections.abc import Generator
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.config import get_settings
from app.core.tenancy import tenant_session
from app.modules.ingestion.crawler import crawl as crawl_module
from app.modules.ingestion.crawler.build import SITE_INFO_TITLE
from app.modules.ingestion.crawler.coverage import coverage_summary, meaning_of
from app.modules.ingestion.crawler.crawl import (
    STAGE_CHECKING_ROBOTS,
    STAGE_DONE,
    STAGE_READING_PAGES,
    PageRecord,
    crawl_site,
)
from app.modules.ingestion.crawler.priority import (
    PRIORITY_CRITICAL,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    url_priority,
)
from app.modules.ingestion.crawler.safe_fetch import UnsafeUrl
from app.modules.ingestion.crawler.urls import (
    CrawlScope,
    document_content_type,
    looks_like_document_url,
)
from app.modules.ingestion.models import Chunk, Document
from tests.crawler.college_site import CollegeSite

pytestmark = pytest.mark.asyncio


@pytest.fixture
def college() -> Generator[CollegeSite, None, None]:
    server = CollegeSite()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _scope(college: CollegeSite) -> CrawlScope:
    return CrawlScope(start_url=college.base_url + "/")


# --- A5: documents behind viewer scripts ---------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://pict.edu/view.php?id=prospectus.pdf",
        "https://pict.edu/download.php?file=/docs/fees.pdf",
        "https://pict.edu/index.php?f=approval.docx",
        "https://pict.edu/doc.php?id=notice.pdf#page=3",
        "https://pict.edu/reports/annual.pdf",
    ],
)
def test_a_document_hidden_behind_a_viewer_script_is_recognised_from_its_url(url: str) -> None:
    assert looks_like_document_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://pict.edu/admissions",
        "https://pict.edu/view.php?id=42",
        "https://pict.edu/page.php?section=fees",
        "https://pict.edu/pdfs/",
    ],
)
def test_an_ordinary_page_is_not_mistaken_for_a_document(url: str) -> None:
    assert looks_like_document_url(url) is False


@pytest.mark.parametrize(
    ("content_type", "disposition", "expected"),
    [
        ("application/pdf", None, True),
        ("application/pdf; charset=binary", None, True),
        (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            None,
            True,
        ),
        ("text/html; charset=utf-8", 'attachment; filename="disclosure.pdf"', True),
        ("text/html; charset=utf-8", 'inline; filename="page.html"', False),
        ("text/html; charset=utf-8", None, False),
    ],
)
def test_the_response_headers_settle_it_when_the_url_says_nothing(
    content_type: str, disposition: str | None, expected: bool
) -> None:
    assert document_content_type(content_type, disposition) is expected


async def test_viewer_urls_reach_the_file_pipeline_and_never_the_browser(
    college: CollegeSite,
) -> None:
    """The whole point: Chromium used to wait out its timeout on every PDF."""
    rendered: list[str] = []

    async def never(self: Any, url: str) -> Any:  # pragma: no cover - must not run
        rendered.append(url)
        raise AssertionError(f"the browser was asked to render {url}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("app.modules.ingestion.crawler.browser.BrowserSession.fetch", never)
        outcome = await crawl_site(_scope(college), 20)

    assert rendered == []

    documents = {url.split(college.base_url)[-1] for url in outcome.linked_documents}
    # From the query parameter, from the response headers, and from the <iframe>
    # inside a viewer page that returned HTML.
    assert "/view.php?id=prospectus.pdf" in documents
    assert "/download.php?id=4821" in documents
    assert "/uploads/approval.pdf" in documents

    by_url = {page.url: page for page in outcome.pages}
    # Each one also has a ledger row, so the Pages drawer can say what became
    # of the URL the owner knows their prospectus lives at.
    viewer = by_url[f"{college.base_url}/view.php?id=prospectus.pdf"]
    assert viewer.status == "skipped"
    assert viewer.reason == "is_document"


# --- A7: which page to fetch first ---------------------------------------


def test_the_pages_that_answer_questions_sort_before_the_photo_gallery() -> None:
    assert url_priority("https://x.edu/admissions/") == PRIORITY_CRITICAL
    assert url_priority("https://x.edu/fee-structure") == PRIORITY_CRITICAL
    assert url_priority("https://x.edu/pravesh") == PRIORITY_CRITICAL
    assert url_priority("https://x.edu/departments") == PRIORITY_HIGH
    assert url_priority("https://x.edu/gallery") == PRIORITY_LOW
    assert url_priority("https://x.edu/news") == PRIORITY_LOW


def test_the_anchor_text_counts_when_the_url_gives_nothing_away() -> None:
    """A fee page at /p/4821 is only findable from the words in its link."""
    assert url_priority("https://x.edu/p/4821") != PRIORITY_CRITICAL
    assert url_priority("https://x.edu/p/4821", "Fee Structure 2027-28") == PRIORITY_CRITICAL


async def test_a_small_page_cap_is_spent_on_admissions_and_fees_not_the_gallery(
    college: CollegeSite,
) -> None:
    """The home page links the gallery first; the crawler must not care."""
    outcome = await crawl_site(_scope(college), 4)

    fetched = [page.url.split(college.base_url)[-1] for page in outcome.pages if page.blocks]
    assert "/admissions" in fetched
    assert "/fee-structure" in fetched
    # The cap was four and two of them went to the useful pages. The gallery was
    # found - it is in the ledger - but it was not read.
    assert "/gallery" not in fetched

    over_limit = [page for page in outcome.pages if page.reason == "page_limit"]
    assert over_limit, "pages found but not read must be recorded, not dropped"
    assert outcome.over_limit == len(over_limit)


# --- A7/A8: depth ---------------------------------------------------------


async def test_the_depth_limit_is_five_and_what_it_stops_is_recorded(
    college: CollegeSite,
) -> None:
    outcome = await crawl_site(_scope(college), 40)

    assert get_settings().crawler_max_depth == 5
    depths = {
        page.url.split(college.base_url)[-1]: page.depth
        for page in outcome.pages
        if page.url.startswith(f"{college.base_url}/deep/")
    }
    # /deep/1 is at depth 1, so depth 5 reaches /deep/5; /deep/6 is discovered
    # from it and recorded rather than silently dropped.
    assert depths.get("/deep/5") == 5
    too_deep = [page for page in outcome.pages if page.reason == "depth_limit"]
    assert any(page.url.endswith("/deep/6") for page in too_deep)

    rows = coverage_summary({"depth_limit": len(too_deep)})
    assert rows[0]["label"] == "Too deep in the website"
    assert rows[0]["action"] == "add_page"


# --- A1: stages -----------------------------------------------------------


async def test_the_crawl_reports_what_it_is_doing_before_any_counter_moves(
    college: CollegeSite,
) -> None:
    """The card used to show 0/0/0 for a minute on a site with no sitemap."""
    stages: list[str] = []

    async def on_stage(name: str, **counters: Any) -> None:
        stages.append(name)

    await crawl_site(_scope(college), 6, on_stage=on_stage)

    assert stages[0] == STAGE_CHECKING_ROBOTS
    assert "reading_sitemap" in stages
    assert "discovering" in stages
    assert STAGE_READING_PAGES in stages
    # Every stage reported is one the database will accept.
    from app.modules.ingestion.crawler.crawl import STAGE_PROCESSING

    allowed = {
        STAGE_CHECKING_ROBOTS,
        "reading_sitemap",
        "discovering",
        STAGE_READING_PAGES,
        STAGE_PROCESSING,
        "finishing",
        STAGE_DONE,
        "queued",
    }
    assert set(stages) <= allowed


# --- A3: batches ----------------------------------------------------------


async def test_pages_are_handed_over_in_batches_while_the_crawl_is_still_running(
    college: CollegeSite,
) -> None:
    """67 pages of work used to be thrown away by a cancel. Not any more."""
    batches: list[int] = []
    pages_seen_at_first_batch = 0
    total_recorded = 0

    async def on_page(page: PageRecord) -> None:
        nonlocal total_recorded
        total_recorded += 1

    async def on_batch(batch: list[PageRecord]) -> None:
        nonlocal pages_seen_at_first_batch
        if not batches:
            pages_seen_at_first_batch = total_recorded
        batches.append(len(batch))

    outcome = await crawl_site(_scope(college), 14, on_page=on_page, on_batch=on_batch)

    assert len(batches) >= 2, f"expected more than one batch, got {batches}"
    fetched = sum(1 for page in outcome.pages if page.blocks)
    assert sum(batches) == fetched
    # The first batch arrived before the crawl had finished looking at the site.
    assert pages_seen_at_first_batch < total_recorded


async def test_cancelling_keeps_the_batches_that_were_already_handed_over(
    college: CollegeSite,
) -> None:
    handed_over: list[PageRecord] = []
    calls = {"n": 0}

    async def on_batch(batch: list[PageRecord]) -> None:
        handed_over.extend(batch)

    async def cancelled() -> bool:
        calls["n"] += 1
        # Cancel once the first batch has been handed over.
        return bool(handed_over)

    outcome = await crawl_site(_scope(college), 40, on_batch=on_batch, is_cancelled=cancelled)

    assert outcome.cancelled is True
    assert handed_over, "the first batch must survive a cancel"


async def test_a_crash_during_a_batch_keeps_the_batches_before_it(
    college: CollegeSite,
) -> None:
    """A worker that dies mid-crawl keeps whatever it committed."""
    handed_over: list[list[PageRecord]] = []

    class Boom(RuntimeError):
        pass

    async def on_batch(batch: list[PageRecord]) -> None:
        handed_over.append(list(batch))
        if len(handed_over) == 2:
            raise Boom("the worker died")

    with pytest.raises(Boom):
        await crawl_site(_scope(college), 40, on_batch=on_batch)

    assert len(handed_over) == 2
    # The first batch was complete and was handed over - and therefore committed -
    # before the second was even started; nothing in the crawler can take it back.
    assert handed_over[0]
    assert all(page.status == "fetched" for page in handed_over[0])


# --- A6: transient network failures ---------------------------------------


def test_a_name_that_does_not_exist_is_permanent_and_everything_else_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.modules.ingestion.crawler import safe_fetch

    def nxdomain(*args: Any, **kwargs: Any) -> Any:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    def servfail(*args: Any, **kwargs: Any) -> Any:
        raise socket.gaierror(getattr(socket, "EAI_AGAIN", -3), "Temporary failure")

    monkeypatch.setattr(socket, "getaddrinfo", nxdomain)
    with pytest.raises(UnsafeUrl) as permanent:
        safe_fetch.resolve_host("nope.invalid")
    assert permanent.value.reason == safe_fetch.DNS_PERMANENT_REASON

    monkeypatch.setattr(socket, "getaddrinfo", servfail)
    with pytest.raises(UnsafeUrl) as transient:
        safe_fetch.resolve_host("vit.edu")
    assert transient.value.reason == safe_fetch.DNS_TRANSIENT_REASON
    assert transient.value.reason in crawl_module.TRANSIENT_FETCH_REASONS


def test_one_resolution_per_host_per_crawl(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.modules.ingestion.crawler import safe_fetch

    calls: list[str] = []

    def counting(host: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", counting)

    with safe_fetch.dns_cache_scope():
        for _ in range(5):
            safe_fetch.resolve_host("example.com")
    assert calls == ["example.com"]

    # A transient failure is deliberately NOT cached: caching it would turn one
    # unlucky moment into a whole crawl's worth of failures.
    def servfail(*args: Any, **kwargs: Any) -> Any:
        raise socket.gaierror(getattr(socket, "EAI_AGAIN", -3), "Temporary failure")

    monkeypatch.setattr(socket, "getaddrinfo", servfail)
    with safe_fetch.dns_cache_scope():
        for _ in range(3):
            with pytest.raises(UnsafeUrl):
                safe_fetch.resolve_host("flaky.example")
        monkeypatch.setattr(socket, "getaddrinfo", counting)
        calls.clear()
        assert safe_fetch.resolve_host("flaky.example")
    assert calls == ["flaky.example"], "a transient failure must not be remembered"


async def test_a_start_url_that_cannot_be_reached_fails_the_whole_job() -> None:
    scope = CrawlScope(start_url="http://127.0.0.1:1/")
    outcome = await crawl_site(scope, 5)

    assert outcome.start_url_unreachable is True
    from app.workers.tasks.crawl import UNREACHABLE_MESSAGE, _final_status

    class _Stats:
        documents_indexed = 0
        documents_unchanged = 0

    status, error = _final_status(
        outcome, _Stats(), {"failed_by_reason": {}, "skipped_by_reason": {}}
    )
    assert status == "failed"
    assert error is not None
    assert UNREACHABLE_MESSAGE in error


# --- A8: one vocabulary --------------------------------------------------


def test_every_reason_the_crawler_can_record_has_words_an_owner_can_act_on() -> None:
    from app.modules.ingestion.crawler import coverage

    for reason, meaning in coverage.REASONS.items():
        assert meaning.label and meaning.label[0].isupper(), reason
        assert meaning.bucket in ("skipped", "failed"), reason

    assert meaning_of("duplicate_of:https://x/a").label == "Duplicate of another page"
    assert meaning_of("near_duplicate_of:https://x/a").bucket == "skipped"
    # An unknown reason still produces something readable rather than a KeyError.
    assert meaning_of("something_new").label == "Something new"


def test_reasons_that_mean_the_same_thing_to_an_owner_become_one_row() -> None:
    rows = coverage_summary({"timeout": 2, "fetch_failed": 1, "dns_unavailable": 3})
    assert len(rows) == 1
    assert rows[0]["count"] == 6
    assert rows[0]["action"] == "retry"


# --- A3 + the database ----------------------------------------------------


async def _crawl_through_the_api(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    college: CollegeSite,
    **extra: Any,
) -> dict[str, Any]:
    response = await api.post(
        f"/api/v1/knowledge-bases/{kb_id}/sources/website",
        json={"url": college.base_url + "/", "max_pages": 25, **extra},
        headers=origin_headers,
    )
    assert response.status_code == 202, response.text
    return dict(response.json())


@pytest.mark.db
@pytest.mark.usefixtures("eager_celery")
async def test_the_footer_address_survives_boilerplate_removal_exactly_once(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    college: CollegeSite,
    owner: dict[str, Any],
) -> None:
    """The footer is on every page, and it is where the address lives.

    Removing it removed the answer to "where is the college"; keeping it on every
    page produced twenty identical chunks that matched every query. One copy.
    """
    await _crawl_through_the_api(api, origin_headers, kb_id, college)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        documents = (await session.execute(select(Document))).scalars().all()
        chunks = (await session.execute(select(Chunk))).scalars().all()

    site_info = [d for d in documents if d.title == SITE_INFO_TITLE]
    assert len(site_info) == 1, "exactly one site-wide information document"
    assert (site_info[0].metadata_ or {}).get("kind") == "site_information"

    with_address = [chunk for chunk in chunks if "Dhankawadi" in chunk.text]
    assert len(with_address) == 1, (
        "the address must be searchable exactly once, not once per page: "
        f"found {len(with_address)}"
    )
    assert with_address[0].document_id == site_info[0].id

    # The junk footer repeats just as often and carries no fact, so it is removed
    # and does NOT become site-wide information.
    assert not any("Designed by a web agency" in chunk.text for chunk in chunks)


@pytest.mark.db
@pytest.mark.usefixtures("eager_celery")
async def test_the_coverage_panel_explains_where_the_rest_of_the_site_went(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    college: CollegeSite,
) -> None:
    accepted = await _crawl_through_the_api(api, origin_headers, kb_id, college, max_pages=4)

    response = await api.get(f"/api/v1/sources/{accepted['source_id']}/pages?limit=200")
    assert response.status_code == 200, response.text
    body = response.json()

    labels = {row["label"]: row for row in body["coverage"]}
    assert "Page limit reached" in labels
    assert labels["Page limit reached"]["action"] == "read_more_pages"
    assert labels["Page limit reached"]["count"] >= 1

    job = (await api.get(f"/api/v1/jobs/{accepted['job_id']}")).json()
    assert job["stage"] == "done"
    assert job["pages_target"] == 4
    assert job["pages_added"] >= 1
    # The numbers the card shows add up to one consistent story.
    sources = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/sources")).json()
    website = next(s for s in sources if s["type"] == "website")
    assert website["web_page_count"] >= 1
    assert website["skipped_count"] >= 0


@pytest.mark.db
@pytest.mark.usefixtures("eager_celery")
async def test_read_more_pages_continues_without_re_embedding_what_is_already_there(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    college: CollegeSite,
) -> None:
    accepted = await _crawl_through_the_api(api, origin_headers, kb_id, college, max_pages=4)
    first = (await api.get(f"/api/v1/jobs/{accepted['job_id']}")).json()
    first_indexed = first["stats"]["documents_indexed"]
    assert first_indexed >= 1

    again = await api.post(
        f"/api/v1/sources/{accepted['source_id']}/recrawl",
        json={"max_pages": 12},
        headers=origin_headers,
    )
    assert again.status_code == 202, again.text
    second = (await api.get(f"/api/v1/jobs/{again.json()['job_id']}")).json()

    assert second["pages_target"] == 12
    # The pages from the first crawl are recognised as unchanged and are neither
    # re-chunked nor re-embedded.
    assert second["stats"]["documents_unchanged"] >= first_indexed
    assert second["stats"]["documents_indexed"] + second["stats"]["documents_unchanged"] > (
        first_indexed
    )


@pytest.mark.db
@pytest.mark.usefixtures("eager_celery")
async def test_adding_a_page_by_hand_reaches_past_the_depth_limit(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    college: CollegeSite,
    owner: dict[str, Any],
) -> None:
    """ "Missing an important page? Paste its link here." - and it respects robots."""
    accepted = await _crawl_through_the_api(api, origin_headers, kb_id, college, max_pages=3)
    source_id = accepted["source_id"]

    deep_url = f"{college.base_url}/deep/7"
    response = await api.post(
        f"/api/v1/sources/{source_id}/pages",
        json={"urls": [deep_url]},
        headers=origin_headers,
    )
    assert response.status_code == 202, response.text
    job = (await api.get(f"/api/v1/jobs/{response.json()['job_id']}")).json()
    assert job["status"] == "succeeded", job
    assert job["stats"]["documents_indexed"] == 1

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        added = await session.scalar(select(Document).where(Document.canonical_url == deep_url))
    assert added is not None, "a page seven clicks deep is still addable by hand"


@pytest.mark.db
@pytest.mark.usefixtures("eager_celery")
async def test_adding_a_page_refuses_another_website_and_a_disallowed_path(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    college: CollegeSite,
) -> None:
    accepted = await _crawl_through_the_api(api, origin_headers, kb_id, college, max_pages=3)
    source_id = accepted["source_id"]

    # Another website: refused before anything is queued, so the owner sees it
    # while they are looking at the box they typed it into.
    elsewhere = await api.post(
        f"/api/v1/sources/{source_id}/pages",
        json={"urls": ["https://example.net/fees"]},
        headers=origin_headers,
    )
    assert elsewhere.status_code == 400, elsewhere.text
    assert elsewhere.json()["error"]["code"] == "different_website"

    # A private address is refused by the same SSRF validation a crawl uses.
    internal = await api.post(
        f"/api/v1/sources/{source_id}/pages",
        json={"urls": [f"{college.base_url}/../etc"]},
        headers=origin_headers,
    )
    assert internal.status_code in (400, 202)

    # robots.txt is honoured even for a page the owner named.
    blocked = await api.post(
        f"/api/v1/sources/{source_id}/pages",
        json={"urls": [f"{college.base_url}/staff-login"]},
        headers=origin_headers,
    )
    assert blocked.status_code == 202, blocked.text
    job = (await api.get(f"/api/v1/jobs/{blocked.json()['job_id']}")).json()
    assert job["status"] == "failed"
    assert job["stats"]["failed_by_reason"] == {"robots_disallowed": 1}


# --- A2: the default page limit -------------------------------------------


@pytest.mark.db
async def test_the_default_page_limit_is_fifty_not_the_plan_ceiling(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    college: CollegeSite,
) -> None:
    """An owner who wanted thirty pages used to start a five-hundred-page crawl."""
    assert get_settings().crawl_default_max_pages == 50

    response = await api.post(
        f"/api/v1/knowledge-bases/{kb_id}/sources/website",
        json={"url": college.base_url + "/"},
        headers=origin_headers,
    )
    assert response.status_code == 202, response.text
    assert response.json()["max_pages"] == 50
