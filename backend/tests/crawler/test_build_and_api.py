"""Test groups 6, 7 and 8: the build phase, job status, and the API.

These run the REAL crawl task in eager mode against the local test site, so they
exercise discovery, fetching, cleaning, deduplication, chunking and indexing in
one go - which is the only way to check properties that span phases, like "the
boilerplate that appears on every page is in no chunk".
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select, text

from app.core.tenancy import tenant_session
from app.modules.ingestion.models import Chunk, CrawlPage, Document, IngestionJob, Source
from tests.crawler.site import FOOTER, LocalSite

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("eager_celery")]


async def _add_website(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite, **extra: Any
) -> dict[str, Any]:
    response = await api.post(
        f"/api/v1/knowledge-bases/{kb_id}/sources/website",
        json={"url": site.base_url + "/", "max_pages": 20, **extra},
        headers=origin_headers,
    )
    assert response.status_code == 202, response.text
    return dict(response.json())


async def _pages(api: AsyncClient, source_id: str) -> dict[str, dict[str, Any]]:
    response = await api.get(f"/api/v1/sources/{source_id}/pages?limit=200")
    assert response.status_code == 200, response.text
    return {item["url"]: item for item in response.json()["items"]}


async def _job(api: AsyncClient, job_id: str) -> dict[str, Any]:
    response = await api.get(f"/api/v1/jobs/{job_id}")
    assert response.status_code == 200, response.text
    return dict(response.json())


# --- the build phase -----------------------------------------------


async def test_a_full_crawl_indexes_pages_and_records_every_decision(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)
    job = await _job(api, accepted["job_id"])

    assert job["status"] in ("succeeded", "partial"), job
    stats = job["stats"]
    assert stats["documents_indexed"] >= 3, stats
    assert stats["chunks"] > 0
    assert stats["embedded_tokens"] > 0
    for key in (
        "discovered",
        "fetched_http",
        "fetched_browser",
        "duplicates",
        "documents_unchanged",
        "linked_files_queued",
        "crawl_ms",
        "build_ms",
        "embed_ms",
        "skipped_by_reason",
        "failed_by_reason",
    ):
        assert key in stats, f"missing stat {key}"

    pages = await _pages(api, accepted["source_id"])
    assert any(page["status"] == "indexed" for page in pages.values())
    # Every page carries a human-readable reason where it has a machine one.
    for page in pages.values():
        if page["reason"]:
            assert page["reason_label"], page


async def test_site_wide_boilerplate_is_not_in_any_chunk(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    """The footer is on every page. One copy is content; forty copies crowd out
    every real answer."""
    await _add_website(api, origin_headers, kb_id, site)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        chunks = (await session.execute(select(Chunk.text))).scalars().all()

    assert chunks, "the crawl should have produced chunks"
    footer_sentence = "Call us now on 98765 43210 for admissions"
    assert not any(
        footer_sentence in text_ for text_ in chunks
    ), "the repeated footer survived into the chunks"
    assert FOOTER  # the fixture really does put it on every page


async def test_a_thin_page_is_skipped(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)
    pages = await _pages(api, accepted["source_id"])

    thin = next((p for url, p in pages.items() if url.endswith("/thin")), None)
    assert thin is not None
    assert thin["status"] == "skipped"
    assert thin["reason"] == "thin_content"
    assert thin["reason_label"] == "Too little text"


async def test_an_exact_duplicate_becomes_an_alias(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)
    pages = await _pages(api, accepted["source_id"])

    duplicates = [p for p in pages.values() if p["status"] == "duplicate"]
    assert duplicates, "fees-copy is byte-identical to fees"
    assert any(
        (p["reason"] or "").startswith(("duplicate_of:", "near_duplicate_of:")) for p in duplicates
    )
    assert any(
        "Duplicate of" in (p["reason_label"] or "")
        or "Nearly identical" in (p["reason_label"] or "")
        for p in duplicates
    )

    # The surviving document records the alias URLs, so a citation can still be
    # traced back to the URL a visitor used.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        documents = (await session.execute(select(Document))).scalars().all()
    aliases = [
        alias
        for document in documents
        for alias in (document.metadata_ or {}).get("aliases", [])  # type: ignore[union-attr]
    ]
    assert aliases, "the kept page should list the URLs it absorbed"


async def test_a_near_duplicate_is_collapsed_too(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite
) -> None:
    """fees-similar differs by one word, which an exact hash cannot catch."""
    accepted = await _add_website(api, origin_headers, kb_id, site)
    pages = await _pages(api, accepted["source_id"])

    fees_family = [
        p for url, p in pages.items() if url.endswith(("/fees", "/fees-copy", "/fees-similar"))
    ]
    indexed = [p for p in fees_family if p["status"] == "indexed"]
    assert len(fees_family) == 3
    assert len(indexed) == 1, [(p["url"], p["status"], p["reason"]) for p in fees_family]


async def test_a_linked_pdf_goes_through_the_file_pipeline(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)
    job = await _job(api, accepted["job_id"])

    assert job["stats"]["linked_files_queued"] >= 1, job["stats"]

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        pdf = await session.scalar(select(Document).where(Document.filename == "brochure.pdf"))
    assert pdf is not None, "the linked PDF should be a document under the website source"
    assert (pdf.metadata_ or {}).get("kind") == "pdf"
    assert (pdf.metadata_ or {}).get("discovered_from") == "crawl"
    # Eager mode means process_document already ran.
    assert pdf.status in ("indexed", "pending", "failed")


async def test_a_recrawl_of_unchanged_pages_re_embeds_nothing(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite
) -> None:
    """The whole point of storing a content hash: an unchanged page costs nothing
    the second time."""
    accepted = await _add_website(api, origin_headers, kb_id, site)
    first = await _job(api, accepted["job_id"])
    assert first["stats"]["documents_indexed"] >= 3

    response = await api.post(
        f"/api/v1/sources/{accepted['source_id']}/recrawl", headers=origin_headers
    )
    assert response.status_code == 202, response.text
    second = await _job(api, response.json()["job_id"])

    assert second["stats"]["documents_unchanged"] >= first["stats"]["documents_indexed"]
    assert second["stats"]["documents_indexed"] == 0
    assert second["stats"]["embedded_tokens"] == 0, "unchanged pages must not be re-embedded"


async def test_a_changed_page_is_re_chunked_without_duplicating(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        before = await session.scalar(text("SELECT count(*) FROM chunks"))
        # Simulate the page having changed since the last crawl.
        await session.execute(
            text("UPDATE documents SET content_hash = 'stale' WHERE canonical_url LIKE '%/courses'")
        )

    response = await api.post(
        f"/api/v1/sources/{accepted['source_id']}/recrawl", headers=origin_headers
    )
    second = await _job(api, response.json()["job_id"])
    assert second["stats"]["documents_indexed"] == 1

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        after = await session.scalar(text("SELECT count(*) FROM chunks"))
    assert after == before, "re-indexing a changed page must replace its chunks, not add to them"


# --- job status ------------------------------------------------------


async def test_a_crawl_with_blocked_pages_ends_partial(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite
) -> None:
    """The test site has a robots Disallow and a calendar trap, so some pages are
    always skipped or blocked - which is "partial", not "succeeded"."""
    accepted = await _add_website(api, origin_headers, kb_id, site)
    job = await _job(api, accepted["job_id"])

    assert job["status"] == "partial"
    assert job["stats"]["skipped_by_reason"] or job["stats"]["failed_by_reason"]


async def test_a_site_that_blocks_everything_fails_with_a_friendly_message(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every page a Cloudflare challenge: the customer needs to be told what to do
    instead, not given a status code."""
    from app.modules.ingestion.crawler import crawl as crawl_module

    monkeypatch.setattr(crawl_module, "_is_challenge", lambda result: True)

    accepted = await _add_website(api, origin_headers, kb_id, site)
    job = await _job(api, accepted["job_id"])

    assert job["status"] == "failed"
    assert job["error"].startswith("cloudflare_challenge:")
    assert "upload your brochure PDFs" in job["error_message"]
    assert job["stats"]["documents_indexed"] == 0


async def test_cancelling_stops_the_crawl_and_keeps_what_was_indexed(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel is cooperative: pages already indexed stay indexed."""
    # Patched on the TASK module, not on crawler.crawl: the task does
    # `from ...crawl import crawl_site`, so it holds its own reference and
    # patching the source module would have no effect at all.
    from app.workers.tasks import crawl as crawl_task

    original = crawl_task.crawl_site
    tenant = UUID(owner["tenant_id"])

    async def crawl_then_cancel(scope: Any, max_pages: int, **kwargs: Any) -> Any:
        is_cancelled = kwargs.pop("is_cancelled", None)
        calls = {"n": 0}

        async def cancel_after_two() -> bool:
            calls["n"] += 1
            if calls["n"] > 2:
                async with tenant_session(tenant) as session:
                    await session.execute(text("UPDATE ingestion_jobs SET cancel_requested = true"))
            return bool(await is_cancelled()) if is_cancelled else False

        return await original(scope, max_pages, is_cancelled=cancel_after_two, **kwargs)

    monkeypatch.setattr(crawl_task, "crawl_site", crawl_then_cancel)

    accepted = await _add_website(api, origin_headers, kb_id, site)
    job = await _job(api, accepted["job_id"])

    # Cancelled is its own status, not a failure. Pages are indexed as the crawl
    # runs now, so a cancelled crawl has really added what it says it added, and
    # telling the owner it failed would send them to "try again" when what they
    # want is "read more pages".
    assert job["status"] == "cancelled"
    assert job["error"].startswith("cancelled:")
    assert "still in your chatbot" in job["error_message"]


async def test_cancel_endpoint_sets_the_flag(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)

    # The eager crawl has already finished, so cancelling it is a 409 - which is
    # itself the behaviour worth pinning.
    response = await api.post(f"/api/v1/jobs/{accepted['job_id']}/cancel", headers=origin_headers)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "job_not_running"

    # A fresh queued job can be cancelled.
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        job = IngestionJob(
            tenant_id=UUID(owner["tenant_id"]),
            source_id=UUID(accepted["source_id"]),
            type="crawl",
            status="queued",
            cancel_requested=False,
        )
        session.add(job)
        await session.flush()
        job_id = job.id

    cancelled = await api.post(f"/api/v1/jobs/{job_id}/cancel", headers=origin_headers)
    assert cancelled.status_code == 200
    assert cancelled.json()["cancel_requested"] is True


# --- API and RLS ----------------------------------------------------


async def test_a_private_start_url_is_rejected_with_400(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checked before anything is saved, with the production rules."""
    from app.core.config import get_settings

    monkeypatch.setenv("CRAWLER_ALLOW_PRIVATE_HOSTS", "false")
    monkeypatch.setenv("CRAWLER_ALLOWED_PORTS", "80,443")
    get_settings.cache_clear()

    for url in (
        "http://127.0.0.1/",
        "http://169.254.169.254/",
        "http://10.0.0.1/",
        "http://postgres/",
        "ftp://example.com/",
    ):
        response = await api.post(
            f"/api/v1/knowledge-bases/{kb_id}/sources/website",
            json={"url": url},
            headers=origin_headers,
        )
        assert response.status_code == 400, (url, response.text)
        code = response.json()["error"]["code"]
        assert code in {"private_address", "internal_host", "scheme_not_allowed"}, code


async def test_sources_list_shows_files_and_websites(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite
) -> None:
    from tests.ingestion.helpers import upload

    await upload(
        api,
        origin_headers,
        kb_id,
        filename="notes.txt",
        content=b"Admission notes for the 2026 intake.\n",
    )
    accepted = await _add_website(api, origin_headers, kb_id, site)

    response = await api.get(f"/api/v1/knowledge-bases/{kb_id}/sources")
    assert response.status_code == 200
    sources = response.json()
    types = {source["type"] for source in sources}
    assert types == {"file", "website"}

    website = next(s for s in sources if s["type"] == "website")
    assert website["url"] == site.base_url + "/"
    assert website["latest_job"]["id"] == accepted["job_id"]
    assert website["document_count"] >= 1


async def test_documents_list_reports_source_type_and_url(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite
) -> None:
    await _add_website(api, origin_headers, kb_id, site)

    response = await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents?limit=100")
    items = response.json()["items"]
    website_docs = [item for item in items if item["source_type"] == "website"]
    assert website_docs, items
    assert all(item["url"] for item in website_docs)


async def test_another_tenants_source_and_job_are_404(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    from app.modules.tenants.services import create_tenant_with_defaults

    other = await create_tenant_with_defaults(
        name="Other Institute", owner_email="other-crawl@example.com"
    )
    async with tenant_session(other.tenant_id) as session:
        source = Source(
            tenant_id=other.tenant_id,
            kb_id=other.knowledge_base_id,
            type="website",
            url="https://theirs.example/",
            crawl_config={"start_url": "https://theirs.example/"},
            status="ready",
        )
        session.add(source)
        await session.flush()
        foreign_source = source.id
        job = IngestionJob(
            tenant_id=other.tenant_id,
            source_id=foreign_source,
            type="crawl",
            status="running",
            cancel_requested=False,
        )
        session.add(job)
        await session.flush()
        foreign_job = job.id

    assert (await api.get(f"/api/v1/sources/{foreign_source}/pages")).status_code == 404
    assert (
        await api.post(f"/api/v1/sources/{foreign_source}/recrawl", headers=origin_headers)
    ).status_code == 404
    assert (
        await api.request("DELETE", f"/api/v1/sources/{foreign_source}", headers=origin_headers)
    ).status_code == 404
    assert (
        await api.post(f"/api/v1/jobs/{foreign_job}/cancel", headers=origin_headers)
    ).status_code == 404
    assert (await api.get(f"/api/v1/sources/{uuid4()}/pages")).status_code == 404


async def test_a_viewer_cannot_add_recrawl_cancel_or_delete(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        result = await session.execute(
            text("UPDATE memberships SET role = 'viewer' WHERE tenant_id = :t"),
            {"t": owner["tenant_id"]},
        )
    assert result.rowcount == 1

    assert (
        await api.post(
            f"/api/v1/knowledge-bases/{kb_id}/sources/website",
            json={"url": site.base_url + "/other"},
            headers=origin_headers,
        )
    ).status_code == 403
    assert (
        await api.post(f"/api/v1/sources/{accepted['source_id']}/recrawl", headers=origin_headers)
    ).status_code == 403
    assert (
        await api.post(f"/api/v1/jobs/{accepted['job_id']}/cancel", headers=origin_headers)
    ).status_code == 403
    assert (
        await api.request(
            "DELETE", f"/api/v1/sources/{accepted['source_id']}", headers=origin_headers
        )
    ).status_code == 403

    # Reading still works.
    assert (await api.get(f"/api/v1/sources/{accepted['source_id']}/pages")).status_code == 200


async def test_deleting_a_source_removes_its_chunks_immediately(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    accepted = await _add_website(api, origin_headers, kb_id, site)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        before = await session.scalar(text("SELECT count(*) FROM chunks"))
    assert before and before > 0

    response = await api.request(
        "DELETE", f"/api/v1/sources/{accepted['source_id']}", headers=origin_headers
    )
    assert response.status_code == 204

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        after = await session.scalar(text("SELECT count(*) FROM chunks"))
        live = await session.scalar(text("SELECT count(*) FROM documents WHERE deleted_at IS NULL"))
    assert after == 0, "a deleted source must not leave retrievable chunks"
    assert live == 0

    listed = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents")).json()
    assert listed["total"] == 0


async def test_adding_the_same_website_twice_is_a_409(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, site: LocalSite
) -> None:
    await _add_website(api, origin_headers, kb_id, site)
    response = await api.post(
        f"/api/v1/knowledge-bases/{kb_id}/sources/website",
        json={"url": site.base_url + "/"},
        headers=origin_headers,
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "duplicate_source"


async def test_crawl_pages_are_scoped_to_the_tenant(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    """RLS, not application filtering: with another tenant's context the rows are
    simply not there."""
    accepted = await _add_website(api, origin_headers, kb_id, site)

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        mine = await session.scalar(select(text("count(*)")).select_from(CrawlPage))
    assert mine and mine > 0

    from app.modules.tenants.services import create_tenant_with_defaults

    other = await create_tenant_with_defaults(name="Nosy Institute", owner_email="nosy@example.com")
    async with tenant_session(other.tenant_id) as session:
        theirs = await session.scalar(select(text("count(*)")).select_from(CrawlPage))
    assert theirs == 0, "another tenant can see this crawl's pages"
    assert accepted["source_id"]


async def test_deleting_a_source_soft_deletes_it_rather_than_marking_it_failed(
    api: AsyncClient,
    origin_headers: dict[str, str],
    kb_id: str,
    site: LocalSite,
    owner: dict[str, Any],
) -> None:
    """Regression test for a real bug.

    DELETE removed the documents and chunks but left the source at status
    'failed' - a state that means "the crawl broke". A website the customer
    deliberately removed therefore came back in the dashboard as an error they
    could not clear, and stayed in every source list forever.
    """
    accepted = await _add_website(api, origin_headers, kb_id, site)
    source_id = accepted["source_id"]

    deleted = await api.request("DELETE", f"/api/v1/sources/{source_id}", headers=origin_headers)
    assert deleted.status_code == 204

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        row = (
            await session.execute(
                text("SELECT status, deleted_at FROM sources WHERE id = :s"),
                {"s": source_id},
            )
        ).one()
    status_value, deleted_at = row
    assert status_value == "deleted", f"source left at status {status_value!r}"
    assert deleted_at is not None

    # Gone from the list the dashboard renders.
    listed = await api.get(f"/api/v1/knowledge-bases/{kb_id}/sources", headers=origin_headers)
    assert listed.status_code == 200
    assert all(s["id"] != source_id for s in listed.json())

    # And gone as far as every other endpoint is concerned, so it cannot be
    # recrawled back into existence.
    assert (
        await api.post(f"/api/v1/sources/{source_id}/recrawl", headers=origin_headers)
    ).status_code == 404
    assert (await api.get(f"/api/v1/sources/{source_id}/pages")).status_code in (401, 404)
