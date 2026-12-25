"""Where uploaded originals live.

The interface is deliberately narrow - put/open/delete a whole object by key -
so that an S3 implementation needs no change at any call site. In particular
nothing outside this module ever sees a filesystem path: callers hold an opaque
key string, which for S3 becomes the object key and for local disk becomes a path
under UPLOAD_DIR.

SECURITY: the key is built from ids we generated (tenant, document) plus an
extension derived from SNIFFED magic bytes. The user's filename never appears in
it. A file called "../../etc/passwd.pdf" is stored as
<tenant>/<document>/original.pdf and its real name lives only in documents.filename,
where it is data rather than a path.
"""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from app.core.config import get_settings

# Extension per sniffed type. Not taken from the upload: see the module docstring.
EXTENSION_BY_KIND: dict[str, str] = {
    "pdf": "pdf",
    "docx": "docx",
    "txt": "txt",
    "md": "md",
    "csv": "csv",
}


def build_object_key(tenant_id: UUID, document_id: UUID, kind: str) -> str:
    """The storage key for a document's original file."""
    extension = EXTENSION_BY_KIND.get(kind, "bin")
    return f"{tenant_id}/{document_id}/original.{extension}"


def document_prefix(tenant_id: UUID, document_id: UUID) -> str:
    """Everything belonging to one document, for deletion."""
    return f"{tenant_id}/{document_id}"


class FileStorage(ABC):
    """Blob storage for uploaded originals."""

    @abstractmethod
    def put_file(self, key: str, source_path: Path) -> None:
        """Stores the file at `source_path` under `key`, replacing any existing
        object. The source is a file the caller already streamed to disk."""

    @abstractmethod
    def open(self, key: str) -> BinaryIO:
        """Opens the stored object for reading. Raises FileNotFoundError if absent."""

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> int:
        """Deletes every object under `prefix`, returning how many went. Missing
        prefixes are not an error - deletion must be safe to retry."""


class LocalFileStorage(FileStorage):
    """Local-disk implementation, rooted at UPLOAD_DIR.

    In Docker that directory is the `uploads` named volume, mounted into both the
    api (which writes) and the worker (which reads and deletes).
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(root or get_settings().upload_dir)

    def _resolve(self, key: str) -> Path:
        """Maps a key to a path, refusing anything that escapes the root.

        Keys are generated from UUIDs so this cannot trigger today; it is here so
        that it still cannot if a future caller ever derives a key from input.
        """
        candidate = (self._root / key).resolve()
        root = self._root.resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"storage key escapes the root: {key!r}")
        return candidate

    def put_file(self, key: str, source_path: Path) -> None:
        target = self._resolve(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        # move, not copy: the source is the caller's temp file and this keeps the
        # upload to a single write of the bytes where the two are on one device.
        shutil.move(str(source_path), str(target))

    def open(self, key: str) -> BinaryIO:
        return self._resolve(key).open("rb")

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def delete_prefix(self, prefix: str) -> int:
        target = self._resolve(prefix)
        if not target.exists():
            return 0
        removed = sum(1 for path in target.rglob("*") if path.is_file())
        shutil.rmtree(target, ignore_errors=True)
        return removed


def get_file_storage() -> FileStorage:
    """The process-wide storage backend. The single place to swap in S3."""
    return LocalFileStorage()
