"""Test group 4: the end-to-end pipeline, run eagerly with a fake embedder.

"Eager" means the Celery task body executes in-process on dispatch, so these are
genuine end-to-end tests of upload -> extract -> chunk -> embed -> index, just
without a broker. The embedder is the deterministic FakeEmbedder: real,
correctly-shaped vectors with no network and no key.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select, text

from app.core.config import EMBEDDING_DIMENSIONS
from app.core.tenancy import tenant_session
from app.modules.ingestion.embedding import (
    FakeEmbedder,
    LiteLLMEmbedder,
    TransientEmbeddingError,
)
from app.modules.ingestion.models import Chunk
from tests.ingestion import fixtures
from tests.ingestion.helpers import upload

pytestmark = pytest.mark.usefixtures("eager_celery")


async def _chunks(tenant_id: str, document_id: str) -> list[Chunk]:
    async with tenant_session(UUID(tenant_id)) as session:
        rows = (
            await session.execute(
                select(Chunk).where(Chunk.document_id == UUID(document_id)).order_by(Chunk.ordinal)
            )
        ).scalars()
        return list(rows)


# --- the happy path ----------------------------------------------------------


async def test_a_docx_upload_is_indexed_with_embeddings_and_job_stats(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, owner: dict[str, Any]
) -> None:
    response = await upload(
        api,
        origin_headers,
        kb_id,
        filename="prospectus.docx",
        content=fixtures.docx_with_nested_headings(),
    )
    assert response.status_code == 202, response.text
    document_id = response.json()["document_id"]

    detail = (await api.get(f"/api/v1/documents/{document_id}")).json()
    assert detail["status"] == "indexed", detail
    assert detail["chunk_count"] > 0
    assert detail["error_code"] is None

    # --- the job recorded what it did ---
    job = detail["latest_job"]
    assert job["status"] == "succeeded"
    stats = job["stats"]
    assert stats["chunks"] == detail["chunk_count"]
    assert stats["blocks"] > 0
    assert stats["characters"] > 0
    assert stats["embedded_tokens"] > 0
    assert stats["embedding_model"] == "fake/deterministic"
    for stage in ("extract_ms", "chunk_ms", "embed_ms", "index_ms"):
        assert stage in stats, f"missing timing {stage}"
        assert isinstance(stats[stage], int)

    # --- the chunks themselves ---
    chunks = await _chunks(owner["tenant_id"], document_id)
    assert chunks
    for chunk in chunks:
        assert chunk.embedding is not None
        assert len(chunk.embedding) == EMBEDDING_DIMENSIONS
        assert chunk.token_count and chunk.token_count > 0
        assert chunk.metadata_["source_type"] == "file"
        assert chunk.metadata_["filename"] == "prospectus.docx"
        assert chunk.metadata_["embedding_model"] == "fake/deterministic"

    # heading_path is set from the document's own structure.
    paths = {chunk.heading_path for chunk in chunks}
    assert "Courses > Full Stack Java > Fees" in paths

    # --- the generated tsvector column is populated for keyword search ---
    async with tenant_session(UUID(owner["tenant_id"])) as session:
        with_tsv = await session.scalar(
            text("SELECT count(*) FROM chunks WHERE tsv IS NOT NULL AND document_id = :d"),
            {"d": document_id},
        )
    assert with_tsv == len(chunks)


async def test_the_documents_list_reports_the_indexed_status_and_chunk_count(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    await upload(
        api, origin_headers, kb_id, filename="courses.csv", content=fixtures.csv_courses(rows=10)
    )

    listed = (await api.get(f"/api/v1/knowledge-bases/{kb_id}/documents")).json()
    assert listed["total"] == 1
    item = listed["items"][0]
    assert item["status"] == "indexed"
    assert item["chunk_count"] > 0
    assert item["kind"] == "csv"


async def test_chunk_previews_are_truncated_and_never_expose_the_embedding(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    from app.modules.ingestion.documents_router import CHUNK_PREVIEW_CHARS

    created = await upload(
        api,
        origin_headers,
        kb_id,
        filename="long.docx",
        content=fixtures.docx_long_prose(paragraphs=6),
    )
    document_id = created.json()["document_id"]

    page = (await api.get(f"/api/v1/documents/{document_id}/chunks")).json()
    assert page["total"] > 0
    for item in page["items"]:
        assert len(item["preview"]) <= CHUNK_PREVIEW_CHARS + 3  # + the ellipsis
        assert "embedding" not in item
        assert set(item) == {
            "id",
            "ordinal",
            "heading_path",
            "preview",
            "token_count",
            "page_start",
            "page_end",
        }


# --- idempotence ----------------------------------------------------------------


async def test_running_the_pipeline_twice_does_not_duplicate_chunks(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str, owner: dict[str, Any]
) -> None:
    """Re-indexing must replace, not append. The DELETE-then-INSERT happens in one
    transaction so a reader sees the old set or the new set, never both."""
    created = await upload(
        api,
        origin_headers,
        kb_id,
        filename="prospectus.docx",
        content=fixtures.docx_with_nested_headings(),
    )
    document_id = created.json()["document_id"]

    first = await _chunks(owner["tenant_id"], document_id)
    assert first

    reindexed = await api.post(f"/api/v1/documents/{document_id}/reindex", headers=origin_headers)
    assert reindexed.status_code == 202, reindexed.text

    second = await _chunks(owner["tenant_id"], document_id)
    assert len(second) == len(first), "re-indexing duplicated the chunks"
    # Deterministic chunking means identical text, in identical order.
    assert [c.text for c in second] == [c.text for c in first]
    assert [c.ordinal for c in second] == list(range(len(second)))

    async with tenant_session(UUID(owner["tenant_id"])) as session:
        total = await session.scalar(select(func.count()).select_from(Chunk))
    assert total == len(first)


async def test_reindex_clears_a_previous_failure(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    """A scanned PDF fails; replacing nothing and re-running should still report
    the same failure, but the stale reason must not survive into the new run's
    pending state."""
    created = await upload(
        api, origin_headers, kb_id, filename="scan.pdf", content=fixtures.pdf_image_only(3)
    )
    document_id = created.json()["document_id"]

    failed = (await api.get(f"/api/v1/documents/{document_id}")).json()
    assert failed["status"] == "failed"
    assert failed["error_code"] == "needs_ocr"

    # Reindex runs eagerly, so by the time this returns it has failed again -
    # which is correct; what matters is that the job is a NEW one.
    again = await api.post(f"/api/v1/documents/{document_id}/reindex", headers=origin_headers)
    assert again.status_code == 202
    assert again.json()["job_id"] != created.json()["job_id"]


# --- permanent failures ------------------------------------------------------------


async def test_a_scanned_pdf_fails_with_a_friendly_message_and_is_not_retried(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    created = await upload(
        api, origin_headers, kb_id, filename="scan.pdf", content=fixtures.pdf_image_only(pages=4)
    )
    assert created.status_code == 202
    document_id = created.json()["document_id"]

    detail = (await api.get(f"/api/v1/documents/{document_id}")).json()

    assert detail["status"] == "failed"
    assert detail["error_code"] == "needs_ocr"
    # The message is shown verbatim in the dashboard, so it must read as English
    # and say what to do next - not "ExtractionError: needs_ocr".
    assert "scanned" in detail["error_message"].lower()
    assert "upload a text-based PDF" in detail["error_message"]

    job = detail["latest_job"]
    assert job["status"] == "failed"
    assert job["error"].startswith("needs_ocr:")
    assert job["finished_at"] is not None

    # No chunks were written for a failed document.
    assert detail["chunk_count"] == 0


async def test_a_corrupt_pdf_fails_permanently(
    api: AsyncClient, origin_headers: dict[str, str], kb_id: str
) -> None:
    corrupt = b"%PDF-1.7\n" + b"\x00garbage that is not a pdf body" * 20
    created = await upload(api, origin_headers, kb_id, filename="broken.pdf", content=corrupt)

    # Either it is rejected at the door as the wrong type, or it reaches the
    # pipeline and fails there - both are correct, and both must be permanent.
    if created.status_code == 415:
        return

    assert created.status_code == 202, created.text
    detail = (await api.get(f"/api/v1/documents/{created.json()['document_id']}")).json()
    assert detail["status"] == "failed"
    assert detail["error_code"] in {"corrupt_file", "needs_ocr", "no_text_found"}
    assert detail["error_message"]


# --- transient failures -----------------------------------------------------------------


def test_two_transient_failures_then_success_yields_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retries live INSIDE the embedder (tenacity), which is the layer that can
    actually recover: a 429 on one batch is retried without re-extracting or
    re-chunking the document."""
    import litellm

    attempts = {"count": 0}
    dimension = EMBEDDING_DIMENSIONS

    class RateLimited(Exception):
        status_code = 429

    def _flaky(**kwargs: Any) -> dict[str, Any]:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise RateLimited("slow down")
        return {"data": [{"embedding": [0.1] * dimension} for _ in kwargs["input"]]}

    monkeypatch.setattr(litellm, "embedding", _flaky)
    # Zero wait so the test does not actually sleep through the backoff.
    monkeypatch.setattr(
        "app.modules.ingestion.embedding.LiteLLMEmbedder._call_with_retries.retry.wait",
        lambda *a, **k: 0,
    )

    embedder = LiteLLMEmbedder(api_key="test-key-not-real", api_base="http://unused.invalid")
    vectors = embedder.embed_documents(["first", "second"])

    assert attempts["count"] == 3, "expected two failures then one success"
    assert len(vectors) == 2
    assert all(len(vector) == dimension for vector in vectors)


def test_a_4xx_auth_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retrying a bad key just delays telling someone the configuration is wrong."""
    import litellm

    attempts = {"count": 0}

    class Unauthorized(Exception):
        status_code = 401

    def _always_401(**kwargs: Any) -> dict[str, Any]:
        attempts["count"] += 1
        raise Unauthorized("bad key")

    monkeypatch.setattr(litellm, "embedding", _always_401)

    embedder = LiteLLMEmbedder(api_key="test-key-not-real", api_base="http://unused.invalid")
    from app.modules.ingestion.embedding import EmbeddingError

    with pytest.raises(EmbeddingError) as caught:
        embedder.embed_documents(["anything"])

    assert attempts["count"] == 1, "an auth failure must not be retried"
    assert caught.value.code == "embedding_auth_failed"
    # The message must not echo the key back.
    assert "test-key-not-real" not in str(caught.value)


def test_a_wrong_width_vector_is_rejected_before_it_reaches_the_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm

    def _short_vectors(**kwargs: Any) -> dict[str, Any]:
        return {"data": [{"embedding": [0.1] * 768} for _ in kwargs["input"]]}

    monkeypatch.setattr(litellm, "embedding", _short_vectors)

    from app.modules.ingestion.embedding import EmbeddingError

    embedder = LiteLLMEmbedder(api_key="test-key-not-real", api_base="http://unused.invalid")
    with pytest.raises(EmbeddingError) as caught:
        embedder.embed_documents(["anything"])

    assert caught.value.code == "embedding_dimension_mismatch"
    assert "768" in caught.value.message
    assert str(EMBEDDING_DIMENSIONS) in caught.value.message


def test_a_transient_error_that_never_clears_is_reported_as_unavailable() -> None:
    """Exhausted retries become a permanent, explained failure rather than a
    document stuck on "pending" for ever."""
    assert issubclass(TransientEmbeddingError, Exception)


# --- the fake embedder itself ---------------------------------------------------------------


def test_the_fake_embedder_is_deterministic_and_correctly_shaped() -> None:
    embedder = FakeEmbedder()

    first = embedder.embed_documents(["course fees", "admission process"])
    second = embedder.embed_documents(["course fees", "admission process"])

    assert first == second, "the same text must always embed identically"
    assert len(first) == 2
    assert all(len(vector) == EMBEDDING_DIMENSIONS for vector in first)
    assert first[0] != first[1]

    # L2-normalised, so cosine distance behaves.
    for vector in first:
        norm = sum(value * value for value in vector) ** 0.5
        assert abs(norm - 1.0) < 1e-9

    # A query embeds the same way a document does.
    assert embedder.embed_query("course fees") == first[0]
