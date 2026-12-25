"""What kind of file is this, really?

The extension is a claim by the uploader, not a fact. An .exe renamed to .pdf
must be rejected, so the decision is made from the file's own leading bytes.

Binary formats (pdf, docx) have unambiguous magic numbers and are identified by
them alone. Plain-text formats (txt, md, csv) have NO magic bytes - that is not a
gap in the detector, it is what "plain text" means - so for those the test is
"does this decode as text at all", and only then does the extension choose which
parser to use. That split matters: sniffing decides whether a file is SAFE to
accept, the extension only decides how to READ something already known to be text.
Choosing the CSV parser for a .txt file would produce poor chunks; it could never
produce a security problem.
"""

from __future__ import annotations

from pathlib import PurePosixPath

import filetype

# Everything the pipeline can ingest. Anything else is a 415.
ALLOWED_KINDS: frozenset[str] = frozenset({"pdf", "docx", "txt", "md", "csv"})

# Human-readable for the error message shown to an institute owner.
ALLOWED_DESCRIPTION = "PDF, Word (.docx), text, Markdown or CSV"

# Extension -> text kind, for files with no magic bytes.
_TEXT_EXTENSIONS: dict[str, str] = {
    ".txt": "txt",
    ".text": "txt",
    ".md": "md",
    ".markdown": "md",
    ".csv": "csv",
    ".tsv": "csv",
}

# How many leading bytes to sniff. filetype needs 262 at most.
SNIFF_BYTES = 2048

# A NUL byte in the first block means binary. No text encoding we accept produces
# one, and it is the classic, cheap binary test.
_NUL = b"\x00"


class UnsupportedFileType(Exception):
    """The file is not one of ALLOWED_KINDS. Always a 415."""

    def __init__(self, detected: str | None) -> None:
        self.detected = detected
        super().__init__(f"unsupported file type: {detected or 'unknown'}")


def _looks_like_text(head: bytes) -> bool:
    if _NUL in head:
        return False
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A multi-byte character cut in half by the sniff boundary is fine; a real
        # decode failure anywhere earlier is not. (Non-UTF-8 text is handled by
        # the extractor, which runs charset-normalizer over the whole file - this
        # check only has to rule out binary.)
        if exc.start < len(head) - 4:
            return False
    return True


def detect_kind(head: bytes, filename: str | None) -> str:
    """The real kind of a file from its leading bytes plus, for text, its name.

    Raises UnsupportedFileType for anything outside ALLOWED_KINDS.
    """
    guess = filetype.guess(head)
    if guess is not None:
        extension = guess.extension
        # A .docx is a zip; filetype reports the specific OOXML type when it can
        # see the [Content_Types].xml entry, and a bare "zip" when it cannot.
        if extension in ALLOWED_KINDS:
            return str(extension)
        raise UnsupportedFileType(extension)

    # No magic bytes: either plain text or something we do not recognise.
    if not _looks_like_text(head):
        raise UnsupportedFileType(None)

    suffix = PurePosixPath(filename or "").suffix.lower()
    kind = _TEXT_EXTENSIONS.get(suffix)
    if kind is None:
        raise UnsupportedFileType(suffix or None)
    return kind
