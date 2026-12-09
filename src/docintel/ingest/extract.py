"""Extract one page at a time so later citations can name a page.

Page numbers are 1-based, matching what a PDF reader shows. A TXT file
has no pages, so the whole file is stored as page 1.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from docintel.ingest.clean import clean_text

PDF_SUFFIXES = {".pdf"}
TEXT_SUFFIXES = {".txt", ".text"}
SUPPORTED_SUFFIXES = PDF_SUFFIXES | TEXT_SUFFIXES


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails validation."""


class CorruptedDocumentError(DocumentValidationError):
    """Raised when a PDF or text file is malformed or unreadable."""


@dataclass(frozen=True)
class PageText:
    """One page of one source file after cleaning."""

    file_name: str
    page_number: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def compute_document_id(content: bytes) -> str:
    """Return a stable, deterministic document ID from file content bytes."""
    digest = hashlib.sha256(content).hexdigest()[:16]
    return f"doc_{digest}"


def normalize_file_type(filename: str) -> str:
    """Return normalized file type ('pdf' or 'txt') or raise DocumentValidationError."""
    suffix = Path(filename).suffix.lower()
    if suffix in PDF_SUFFIXES:
        return "pdf"
    if suffix in TEXT_SUFFIXES:
        return "txt"
    raise DocumentValidationError(
        f"Unsupported file type '{suffix}'. Use .pdf or .txt."
    )


def validate_upload(
    filename: str,
    content: bytes,
    max_bytes: int = 25 * 1024 * 1024,
) -> str:
    """Validate upload filename, extension, size, and non-emptiness."""
    if not filename or not filename.strip():
        raise DocumentValidationError("Filename must not be empty.")
    file_type = normalize_file_type(filename)
    if not content:
        raise DocumentValidationError("Uploaded file is empty.")
    if len(content) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise DocumentValidationError(
            f"File exceeds maximum allowed size of {max_mb:.1f} MB."
        )
    return file_type


def extract_document(path: Path, display_name: str | None = None) -> list[PageText]:
    """Read a PDF or TXT file and return non-empty cleaned pages."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    file_name = display_name or path.name
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        pages = _extract_pdf(path, file_name=file_name)
    elif suffix in TEXT_SUFFIXES:
        pages = _extract_txt(path, file_name=file_name)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Use .pdf or .txt."
        )

    return [page for page in pages if page.text]


def _extract_pdf(path: Path, file_name: str | None = None) -> list[PageText]:
    name = file_name or path.name
    try:
        reader = PdfReader(str(path))
        if getattr(reader, "is_encrypted", False):
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                raise CorruptedDocumentError(
                    f"Encrypted PDF cannot be read '{name}': {exc}"
                ) from exc
            if not decrypted:
                raise CorruptedDocumentError(
                    f"Password-protected PDF cannot be read '{name}'."
                )

        pages: list[PageText] = []
        for index, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            pages.append(
                PageText(
                    file_name=name,
                    page_number=index,
                    text=clean_text(raw),
                )
            )
        return pages
    except CorruptedDocumentError:
        raise
    except (PdfReadError, OSError, ValueError, KeyError, IndexError) as exc:
        raise CorruptedDocumentError(
            f"Malformed or unreadable PDF '{name}': {exc}"
        ) from exc


def _extract_txt(path: Path, file_name: str | None = None) -> list[PageText]:
    name = file_name or path.name
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise CorruptedDocumentError(f"Unreadable text file '{name}': {exc}") from exc

    # Reject binary payloads disguised as .txt
    if b"\x00" in raw_bytes[:4096]:
        raise CorruptedDocumentError(f"Text file '{name}' appears to contain binary data.")

    raw = raw_bytes.decode("utf-8", errors="replace")
    return [
        PageText(
            file_name=name,
            page_number=1,
            text=clean_text(raw),
        )
    ]
