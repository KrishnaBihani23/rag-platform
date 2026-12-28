"""PDFs and Word files linked from a crawled website.

A PDF linked from a website is the same thing as a PDF someone uploaded, so it
goes through the EXISTING file pipeline rather than a parallel implementation -
same extractors, same chunker, same storage layout, same failure handling. The
only difference is where it came from, which is recorded on the document.

Downloaded through safe_fetch like everything else: a link in a page's HTML is
attacker-influenced input exactly as much as the URL the customer typed.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.modules.ingestion.crawler.safe_fetch import build_client, fetch
from app.modules.ingestion.filetypes import SNIFF_BYTES, UnsupportedFileType, detect_kind
from app.modules.ingestion.models import Document, IngestionJob
from app.modules.ingestion.storage import build_object_key, get_file_storage

logger = structlog.get_logger(__name__)


async def download_linked_document(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    kb_id: UUID,
    source_id: UUID,
    url: str,
) -> bool:
    """Downloads one linked file and queues it for the file pipeline.

    Returns True if a new document was created. Returns False - rather than
    raising - for anything that is merely disappointing (already have it, wrong
    type, too big), because a crawl must not fail over one bad link.
    """
    settings = get_settings()

    client = build_client(settings)
    try:
        result = await fetch(
            client,
            url,
            settings=settings,
            # A PDF is not text/html, so the page content-type filter must be off.
            allowed_content_types=None,
            # The same ceiling an uploaded file gets.
            max_bytes=settings.max_upload_bytes,
            allow_private_host=True,
        )
    finally:
        await client.aclose()

    if result.status_code != 200 or not result.content:
        logger.info("linked_document_unavailable", url=url, status=result.status_code)
        return False
    if result.truncated:
        logger.info("linked_document_too_large", url=url)
        return False

    filename = url.rstrip("/").rsplit("/", 1)[-1] or "document"

    try:
        kind = detect_kind(result.content[:SNIFF_BYTES], filename)
    except UnsupportedFileType:
        # The link said .pdf; the bytes disagreed.
        logger.info("linked_document_wrong_type", url=url)
        return False

    content_hash = hashlib.sha256(result.content).hexdigest()
    existing = await session.scalar(
        select(Document.id).where(
            Document.kb_id == kb_id,
            Document.content_hash == content_hash,
            Document.deleted_at.is_(None),
        )
    )
    if existing is not None:
        logger.info("linked_document_duplicate", url=url, document_id=str(existing))
        return False

    document_id = uuid4()
    storage_key = build_object_key(tenant_id, document_id, kind)

    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(result.content)
        temp_path = Path(handle.name)
    try:
        get_file_storage().put_file(storage_key, temp_path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)

    document = Document(
        id=document_id,
        tenant_id=tenant_id,
        kb_id=kb_id,
        source_id=source_id,
        url=url,
        canonical_url=None,
        filename=filename,
        title=filename,
        content_hash=content_hash,
        metadata_={
            "kind": kind,
            "size_bytes": len(result.content),
            "storage_key": storage_key,
            "discovered_from": "crawl",
            "source_url": url,
        },
        status="pending",
        version=1,
    )
    session.add(document)
    await session.flush()

    job = IngestionJob(
        tenant_id=tenant_id,
        source_id=source_id,
        document_id=document_id,
        type="upload",
        status="queued",
        stats=None,
        error=None,
    )
    session.add(job)
    await session.flush()
    job_id = job.id

    # Committed before the task is enqueued, for the same reason uploads are: a
    # worker that picks the task up first would not find the document.
    await session.commit()

    from app.workers.tasks.ingestion import process_document

    process_document.delay(str(tenant_id), str(document_id), str(job_id))
    logger.info(
        "linked_document_queued",
        url=url,
        document_id=str(document_id),
        kind=kind,
        size_bytes=len(result.content),
    )
    return True
