"""File upload and document management.

Every handler takes its session from get_tenant_db, so RLS is already applied and
no query here filters by tenant_id itself. The consequence is that an id belonging
to another tenant is invisible rather than forbidden, which is why every
"not yours" case is the same 404 as "does not exist" - a 403 would confirm the row
exists, which is itself a leak.

The upload path is the only place in the application that touches untrusted bytes,
so it is written defensively and in a fixed order:

  1. Stream to a temp file, counting as we go. The request is never held in
     memory, and the size limit is enforced DURING the read - checking
     Content-Length would trust a header the client controls.
  2. Sniff the real type from the leading bytes. The extension is a claim.
  3. Hash while streaming, so the duplicate check costs no extra pass.
  4. Check the plan limit.
  5. Create the document and job rows and COMMIT.
  6. Only then enqueue the Celery task.

Step 6 last is not a detail: a task enqueued before the commit can be picked up by
a worker in the milliseconds before the row is visible, and the worker then fails
with "document not found" on a document that is about to exist.
"""

from __future__ import annotations

import hashlib
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.tenancy import tenant_session
from app.modules.auth.deps import Principal, TenantDb, require_role
from app.modules.billing.models import Plan, Subscription
from app.modules.ingestion.filetypes import (
    ALLOWED_DESCRIPTION,
    SNIFF_BYTES,
    UnsupportedFileType,
    detect_kind,
)
from app.modules.ingestion.models import Chunk, Document, IngestionJob, KnowledgeBase, Source
from app.modules.ingestion.storage import build_object_key, get_file_storage

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["documents"])

# Roles allowed to change a knowledge base's contents. A viewer can read
# everything below and write nothing.
WRITE_ROLES = ("owner", "admin")
WriterPrincipal = Annotated[Principal, Depends(require_role(*WRITE_ROLES))]

# The lazily created source that every uploaded file hangs off.
FILE_SOURCE_NAME = "Uploaded files"

# Bytes read per chunk while streaming an upload to disk.
_STREAM_CHUNK = 1024 * 1024

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
# Characters of chunk text returned in the preview list.
CHUNK_PREVIEW_CHARS = 300


# --- response models ---------------------------------------------------------


class UploadAccepted(BaseModel):
    document_id: UUID
    job_id: UUID
    filename: str
    kind: str
    size_bytes: int
    status: str


class DocumentSummary(BaseModel):
    id: UUID
    filename: str | None
    title: str | None
    kind: str | None
    # "file" or "website": the dashboard shows a different icon for each, and a
    # crawled page has a URL where an upload has a filename.
    source_type: str | None = None
    url: str | None = None
    size_bytes: int | None
    status: str
    chunk_count: int
    # False means "in the library but not answered from" - see the enabled
    # column. The dashboard shows this as a "Use in answers" switch.
    enabled: bool = True
    error_code: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class EnabledPatch(BaseModel):
    enabled: bool


class DocumentPage(BaseModel):
    items: list[DocumentSummary]
    total: int
    limit: int
    offset: int
    # Chunks the bot can actually answer from: enabled, undeleted documents only.
    # Shown as "in your chatbot", which would be a lie if it counted documents
    # the customer has switched off.
    answerable_chunk_count: int = 0


class JobSummary(BaseModel):
    id: UUID
    type: str
    status: str
    document_id: UUID | None
    stats: dict[str, Any] | None
    error: str | None
    # `error` is stored as "code: message"; the dashboard shows only the message.
    error_message: str | None = None
    cancel_requested: bool = False
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime


class DocumentDetail(DocumentSummary):
    kb_id: UUID
    source_id: UUID
    latest_job: JobSummary | None


class ChunkPreview(BaseModel):
    id: UUID
    ordinal: int
    heading_path: str | None
    preview: str
    token_count: int | None
    page_start: int | None
    page_end: int | None


class ChunkPage(BaseModel):
    items: list[ChunkPreview]
    total: int
    limit: int
    offset: int


# --- helpers -----------------------------------------------------------------


async def _require_knowledge_base(db: AsyncSession, kb_id: UUID) -> KnowledgeBase:
    """The knowledge base, or 404. Another tenant's id is simply not visible."""
    knowledge_base = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if knowledge_base is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found."
        )
    return knowledge_base


async def _require_document(db: AsyncSession, document_id: UUID) -> Document:
    """A live document, or 404. A soft-deleted one is gone as far as the API is
    concerned."""
    document = await db.scalar(
        select(Document).where(Document.id == document_id, Document.deleted_at.is_(None))
    )
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return document


async def _file_source(db: AsyncSession, tenant_id: UUID, kb_id: UUID) -> Source:
    """The knowledge base's single `file` source, created on first upload.

    One source per knowledge base rather than one per file: a "source" is where
    content comes from, and for uploads that is "the user's own files" collectively.
    Each file is a DOCUMENT under it.
    """
    source = await db.scalar(
        select(Source)
        .where(Source.kb_id == kb_id, Source.type == "file")
        .order_by(Source.created_at)
        .limit(1)
    )
    if source is not None:
        return source

    source = Source(
        tenant_id=tenant_id,
        kb_id=kb_id,
        type="file",
        url=None,
        crawl_config=None,
        status="ready",
    )
    db.add(source)
    await db.flush()
    logger.info(
        "file_source_created", tenant_id=str(tenant_id), kb_id=str(kb_id), source_id=str(source.id)
    )
    return source


async def _document_limit(db: AsyncSession) -> int | None:
    """The tenant's max_documents, or None when the plan does not cap it.

    `plans` is a global table with no RLS, but `subscriptions` is tenant-scoped, so
    the join can only ever reach this tenant's own plan.
    """
    limits = await db.scalar(
        select(Plan.limits).join(Subscription, Subscription.plan_id == Plan.id).limit(1)
    )
    if not isinstance(limits, dict):
        return None
    value = limits.get("max_documents")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


async def _live_document_count(db: AsyncSession) -> int:
    count = await db.scalar(
        select(func.count()).select_from(Document).where(Document.deleted_at.is_(None))
    )
    return int(count or 0)


async def _chunk_counts(db: AsyncSession, document_ids: list[UUID]) -> dict[UUID, int]:
    """Chunk counts for many documents in one query, to avoid an N+1 on the list.

    ACTIVE INDEX VERSION ONLY. A re-index writes the new version's chunks beside
    the old ones and flips active_index_version when it is ready - and leaves the
    old chunks in place so flipping back is instant. Counting every version made a
    document that had been re-indexed three times report four times its real
    size, in a figure the dashboard presents as "pieces the chatbot can use".
    """
    if not document_ids:
        return {}
    rows = (
        await db.execute(
            select(Chunk.document_id, func.count())
            .join(Document, Document.id == Chunk.document_id)
            .join(KnowledgeBase, KnowledgeBase.id == Document.kb_id)
            .where(
                Chunk.document_id.in_(document_ids),
                Chunk.index_version == KnowledgeBase.active_index_version,
            )
            .group_by(Chunk.document_id)
        )
    ).all()
    return {row[0]: int(row[1]) for row in rows}


async def _source_types(db: AsyncSession, source_ids: list[UUID]) -> dict[UUID, str]:
    """source_id -> type, in one query, to avoid an N+1 on the document list."""
    if not source_ids:
        return {}
    rows = (
        await db.execute(select(Source.id, Source.type).where(Source.id.in_(set(source_ids))))
    ).all()
    return {row[0]: row[1] for row in rows}


async def _latest_job(db: AsyncSession, document_id: UUID) -> IngestionJob | None:
    job: IngestionJob | None = await db.scalar(
        select(IngestionJob)
        .where(IngestionJob.document_id == document_id)
        .order_by(IngestionJob.created_at.desc())
        .limit(1)
    )
    return job


def _job_summary(job: IngestionJob) -> JobSummary:
    message = None
    if job.error:
        message = job.error.split(": ", 1)[1] if ": " in job.error else job.error
    return JobSummary(
        id=job.id,
        type=job.type,
        status=job.status,
        document_id=job.document_id,
        stats=dict(job.stats) if job.stats else None,
        error=job.error,
        error_message=message,
        cancel_requested=bool(job.cancel_requested),
        started_at=job.started_at,
        finished_at=job.finished_at,
        created_at=job.created_at,
    )


def _document_summary(
    document: Document, chunk_count: int, source_type: str | None = None
) -> DocumentSummary:
    metadata = dict(document.metadata_ or {})
    return DocumentSummary(
        id=document.id,
        filename=document.filename,
        title=document.title,
        kind=str(metadata["kind"]) if metadata.get("kind") else None,
        source_type=source_type,
        url=document.canonical_url or document.url,
        size_bytes=int(metadata["size_bytes"]) if metadata.get("size_bytes") else None,  # type: ignore[call-overload]
        status=document.status,
        chunk_count=chunk_count,
        enabled=document.enabled,
        error_code=str(metadata["error_code"]) if metadata.get("error_code") else None,
        error_message=str(metadata["error_message"]) if metadata.get("error_message") else None,
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


# --- upload --------------------------------------------------------------------


@router.post(
    "/knowledge-bases/{kb_id}/files",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_file(
    kb_id: UUID,
    principal: WriterPrincipal,
    file: UploadFile = File(...),  # noqa: B008 - FastAPI's own idiom for a form field
) -> UploadAccepted:
    """Accepts ONE file. The dashboard sends several requests for several files -
    one request per file means one failure does not take the others with it, and
    progress can be reported per file.

    This handler opens its own transactions instead of taking the request-scoped
    one from get_tenant_db, for two reasons: nothing should hold a database
    connection while streaming a possibly-slow 20 MB upload off the wire, and the
    Celery task must be enqueued strictly AFTER the rows are committed - which
    needs the commit to happen inside the handler, not when it returns.
    """
    assert principal.tenant_id is not None  # guaranteed by require_role
    tenant_id = principal.tenant_id
    user_id = principal.user_id
    settings = get_settings()

    # A short first transaction: reject an unknown knowledge base before reading
    # (and charging the user's bandwidth for) the whole file.
    async with tenant_session(tenant_id, user_id) as session:
        await _require_knowledge_base(session, kb_id)

    # --- 1-3: stream to disk, counting and hashing as we go ------------------
    digest = hashlib.sha256()
    size = 0
    head = b""
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            temp_path = Path(handle.name)
            while True:
                block = await file.read(_STREAM_CHUNK)
                if not block:
                    break
                size += len(block)
                if size > settings.max_upload_bytes:
                    raise AppError(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        "file_too_large",
                        f"This file is larger than {settings.max_upload_mb} MB. "
                        "Please upload a smaller file.",
                        {"max_upload_mb": settings.max_upload_mb},
                    )
                if len(head) < SNIFF_BYTES:
                    head += block[: SNIFF_BYTES - len(head)]
                digest.update(block)
                handle.write(block)

        if size == 0:
            raise AppError(
                status.HTTP_400_BAD_REQUEST,
                "empty_file",
                "This file is empty.",
            )

        try:
            kind = detect_kind(head, file.filename)
        except UnsupportedFileType as exc:
            raise AppError(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "unsupported_file_type",
                f"We cannot read this kind of file. Please upload a {ALLOWED_DESCRIPTION} file.",
                {"detected": exc.detected},
            ) from exc

        content_hash = digest.hexdigest()

        # --- 4-5: one transaction for the checks and the rows ----------------
        # The duplicate and plan-limit checks sit in the SAME transaction as the
        # INSERT, so two concurrent uploads cannot both pass the limit check and
        # both insert. (The partial unique index on (kb_id, content_hash) is the
        # real backstop for duplicates; this check exists to give a clear 409
        # instead of an integrity error.)
        async with tenant_session(tenant_id, user_id) as session:
            knowledge_base = await _require_knowledge_base(session, kb_id)

            existing = await session.scalar(
                select(Document.id).where(
                    Document.kb_id == kb_id,
                    Document.content_hash == content_hash,
                    Document.deleted_at.is_(None),
                )
            )
            if existing is not None:
                raise AppError(
                    status.HTTP_409_CONFLICT,
                    "duplicate_document",
                    "This file has already been uploaded to this knowledge base.",
                    {"document_id": str(existing)},
                )

            limit = await _document_limit(session)
            if limit is not None and await _live_document_count(session) >= limit:
                raise AppError(
                    status.HTTP_403_FORBIDDEN,
                    "plan_limit_reached",
                    f"Your plan allows {limit} documents. Delete a document or upgrade "
                    "your plan to add more.",
                    {"max_documents": limit},
                )

            source = await _file_source(session, tenant_id, kb_id)
            document_id = uuid4()
            storage_key = build_object_key(tenant_id, document_id, kind)

            document = Document(
                id=document_id,
                tenant_id=tenant_id,
                kb_id=knowledge_base.id,
                source_id=source.id,
                url=None,
                canonical_url=None,
                # The user's own filename, kept as DATA. It never reaches a path:
                # storage_key is built from ids and the sniffed kind.
                filename=file.filename,
                title=file.filename,
                content_hash=content_hash,
                metadata_={
                    "kind": kind,
                    "size_bytes": size,
                    "storage_key": storage_key,
                    "content_type_claimed": file.content_type,
                },
                status="pending",
                version=1,
            )
            session.add(document)
            await session.flush()

            job = IngestionJob(
                tenant_id=tenant_id,
                source_id=source.id,
                document_id=document_id,
                type="upload",
                status="queued",
                stats=None,
                error=None,
            )
            session.add(job)
            await session.flush()
            job_id = job.id

            # Inside the transaction, so a rollback cannot leave an orphan file,
            # and a committed document always has its bytes on disk.
            get_file_storage().put_file(storage_key, temp_path)
            temp_path = None  # put_file moved it
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)

    # --- 6: the transaction above is now committed; only now enqueue ---------
    from app.workers.tasks.ingestion import process_document

    process_document.delay(str(tenant_id), str(document_id), str(job_id))
    logger.info(
        "upload_accepted",
        tenant_id=str(tenant_id),
        document_id=str(document_id),
        job_id=str(job_id),
        kind=kind,
        size_bytes=size,
    )

    return UploadAccepted(
        document_id=document_id,
        job_id=job_id,
        filename=file.filename or "",
        kind=kind,
        size_bytes=size,
        status="pending",
    )


# --- reads ----------------------------------------------------------------------


@router.get("/knowledge-bases/{kb_id}/documents")
async def list_documents(
    kb_id: UUID,
    db: TenantDb,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentPage:
    await _require_knowledge_base(db, kb_id)

    conditions = [Document.kb_id == kb_id, Document.deleted_at.is_(None)]
    if status_filter:
        conditions.append(Document.status == status_filter)

    total = int(await db.scalar(select(func.count()).select_from(Document).where(*conditions)) or 0)
    documents = (
        (
            await db.execute(
                select(Document)
                .where(*conditions)
                .order_by(Document.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        )
        .scalars()
        .all()
    )

    counts = await _chunk_counts(db, [document.id for document in documents])
    source_types = await _source_types(db, [document.source_id for document in documents])
    answerable = await db.scalar(
        select(func.count(Chunk.id))
        .select_from(Chunk)
        .join(Document, Document.id == Chunk.document_id)
        .join(KnowledgeBase, KnowledgeBase.id == Document.kb_id)
        .where(
            Document.kb_id == kb_id,
            Document.deleted_at.is_(None),
            Document.enabled.is_(True),
            Chunk.index_version == KnowledgeBase.active_index_version,
        )
    )
    return DocumentPage(
        items=[
            _document_summary(d, counts.get(d.id, 0), source_types.get(d.source_id))
            for d in documents
        ],
        total=total,
        limit=limit,
        offset=offset,
        answerable_chunk_count=int(answerable or 0),
    )


@router.get("/documents/{document_id}")
async def get_document(document_id: UUID, db: TenantDb) -> DocumentDetail:
    document = await _require_document(db, document_id)
    counts = await _chunk_counts(db, [document.id])
    job = await _latest_job(db, document.id)
    source_types = await _source_types(db, [document.source_id])

    summary = _document_summary(
        document, counts.get(document.id, 0), source_types.get(document.source_id)
    )
    return DocumentDetail(
        **summary.model_dump(),
        kb_id=document.kb_id,
        source_id=document.source_id,
        latest_job=_job_summary(job) if job else None,
    )


@router.get("/documents/{document_id}/chunks")
async def list_document_chunks(
    document_id: UUID,
    db: TenantDb,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChunkPage:
    """A preview of a document's chunks, so a user can see what the bot will read.

    Truncated text only: the full text of every chunk is the whole document, which
    is not what this endpoint is for, and the embedding is never exposed.
    """
    document = await _require_document(db, document_id)
    knowledge_base = await _require_knowledge_base(db, document.kb_id)
    active = knowledge_base.active_index_version

    total = int(
        await db.scalar(
            select(func.count())
            .select_from(Chunk)
            .where(Chunk.document_id == document_id, Chunk.index_version == active)
        )
        or 0
    )
    chunks = (
        (
            await db.execute(
                select(Chunk)
                .where(Chunk.document_id == document_id, Chunk.index_version == active)
                .order_by(Chunk.ordinal)
                .limit(limit)
                .offset(offset)
            )
        )
        .scalars()
        .all()
    )

    items = []
    for chunk in chunks:
        metadata = dict(chunk.metadata_ or {})
        preview = chunk.text[:CHUNK_PREVIEW_CHARS]
        if len(chunk.text) > CHUNK_PREVIEW_CHARS:
            preview += "..."
        items.append(
            ChunkPreview(
                id=chunk.id,
                ordinal=chunk.ordinal,
                heading_path=chunk.heading_path,
                preview=preview,
                token_count=chunk.token_count,
                page_start=metadata.get("page_start"),  # type: ignore[arg-type]
                page_end=metadata.get("page_end"),  # type: ignore[arg-type]
            )
        )

    return ChunkPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/jobs/{job_id}")
async def get_job(job_id: UUID, db: TenantDb) -> JobSummary:
    job = await db.scalar(select(IngestionJob).where(IngestionJob.id == job_id))
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return _job_summary(job)


# --- writes -----------------------------------------------------------------------


@router.patch("/documents/{document_id}")
async def set_document_enabled(
    document_id: UUID,
    payload: EnabledPatch,
    principal: WriterPrincipal,
) -> DocumentSummary:
    """Turns a document on or off for answering.

    Not a delete: the document, its chunks and its embeddings all stay. The next
    retrieval simply will not see it, because `enabled` is filtered in the SQL of
    both search arms. Re-enabling is instant and costs nothing - no re-embedding,
    no re-crawl.
    """
    assert principal.tenant_id is not None
    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        document = await session.scalar(
            select(Document).where(Document.id == document_id, Document.deleted_at.is_(None))
        )
        if document is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        document.enabled = payload.enabled
        await session.flush()

        counts = await _chunk_counts(session, [document.id])
        source_types = await _source_types(session, [document.source_id])
        summary = _document_summary(
            document, counts.get(document.id, 0), source_types.get(document.source_id)
        )

    logger.info(
        "document_enabled_changed",
        tenant_id=str(principal.tenant_id),
        document_id=str(document_id),
        enabled=payload.enabled,
    )
    return summary


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: UUID, principal: WriterPrincipal) -> None:
    """Soft-deletes the document and HARD-deletes its chunks, in one transaction.

    The chunks go immediately rather than in the background because they are the
    part that is actually visible: as long as a chunk exists the bot can quote it,
    so "deleted" has to mean "no longer retrievable" the moment the request
    returns. The document row itself survives as a tombstone (the partial unique
    index on content_hash is scoped to deleted_at IS NULL, so the same file can be
    uploaded again), and the FILE is reclaimed by a task afterwards - a few stale
    bytes on a disk nobody can reach are not a disclosure.
    """
    assert principal.tenant_id is not None

    async with tenant_session(principal.tenant_id, principal.user_id) as session:
        document = await _require_document(session, document_id)
        await session.execute(delete(Chunk).where(Chunk.document_id == document.id))
        await session.execute(
            update(Document)
            .where(Document.id == document.id)
            .values(status="deleted", deleted_at=datetime.now(UTC))
        )

    from app.workers.tasks.ingestion import remove_document_file

    remove_document_file.delay(str(principal.tenant_id), str(document_id))
    logger.info(
        "document_deleted", tenant_id=str(principal.tenant_id), document_id=str(document_id)
    )


@router.post("/documents/{document_id}/reindex", status_code=status.HTTP_202_ACCEPTED)
async def reindex_document(document_id: UUID, principal: WriterPrincipal) -> UploadAccepted:
    """Re-runs the pipeline on an already-uploaded file.

    Used after a failure, or after changing the knowledge base's chunking config.
    The existing chunks stay in place until the new ones replace them in one
    transaction, so the bot keeps answering from the old set meanwhile.
    """
    assert principal.tenant_id is not None
    tenant_id = principal.tenant_id

    async with tenant_session(tenant_id, principal.user_id) as session:
        document = await _require_document(session, document_id)

        metadata = dict(document.metadata_ or {})
        storage_key = metadata.get("storage_key")
        if not isinstance(storage_key, str) or not get_file_storage().exists(storage_key):
            raise AppError(
                status.HTTP_409_CONFLICT,
                "file_missing",
                "The original file is no longer available. Please upload it again.",
            )

        # Clear a previous failure so the dashboard does not keep showing a stale
        # reason while the new run is in flight.
        metadata.pop("error_code", None)
        metadata.pop("error_message", None)
        await session.execute(
            update(Document)
            .where(Document.id == document.id)
            .values(status="pending", metadata_=metadata)
        )

        job = IngestionJob(
            tenant_id=tenant_id,
            source_id=document.source_id,
            document_id=document.id,
            type="reindex",
            status="queued",
            stats=None,
            error=None,
        )
        session.add(job)
        await session.flush()
        job_id = job.id
        document_filename = document.filename

    from app.workers.tasks.ingestion import process_document

    process_document.delay(str(tenant_id), str(document_id), str(job_id))
    logger.info(
        "document_reindex_queued",
        tenant_id=str(tenant_id),
        document_id=str(document_id),
        job_id=str(job_id),
    )

    return UploadAccepted(
        document_id=document_id,
        job_id=job_id,
        filename=document_filename or "",
        kind=str(metadata.get("kind") or ""),
        size_bytes=int(metadata.get("size_bytes") or 0),  # type: ignore[call-overload]
        status="pending",
    )
