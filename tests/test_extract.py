from pathlib import Path

import pytest
from pypdf import PdfWriter

from docintel.ingest.extract import (
    CorruptedDocumentError,
    DocumentValidationError,
    compute_document_id,
    extract_document,
    validate_upload,
)
from tests.conftest import create_text_pdf


def test_extract_txt_is_one_page(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("Paragraph one.\n\nParagraph two.\n", encoding="utf-8")

    pages = extract_document(path)

    assert len(pages) == 1
    assert pages[0].file_name == "note.txt"
    assert pages[0].page_number == 1
    assert "Paragraph one." in pages[0].text
    assert "Paragraph two." in pages[0].text


def test_extract_txt_drops_whitespace_only_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("  \n\t\n", encoding="utf-8")
    assert extract_document(path) == []


def test_malformed_pdf_raises_corrupted_error(tmp_path: Path) -> None:
    path = tmp_path / "malformed.pdf"
    path.write_bytes(b"%PDF-1.4\nnot-valid-pdf-objects")
    with pytest.raises(CorruptedDocumentError):
        extract_document(path)


def test_multipage_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    path = create_text_pdf(
        tmp_path / "sample.pdf",
        ["First page content.", "Second page content."],
    )
    pages = extract_document(path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "First page" in pages[0].text
    assert pages[1].page_number == 2
    assert "Second page" in pages[1].text


def test_validate_upload_and_stable_document_id() -> None:
    assert validate_upload("doc.pdf", b"1234", max_bytes=100) == "pdf"
    assert compute_document_id(b"abc") == compute_document_id(b"abc")
    with pytest.raises(DocumentValidationError, match="empty"):
        validate_upload("doc.txt", b"", max_bytes=100)
    with pytest.raises(DocumentValidationError, match="maximum"):
        validate_upload("doc.txt", b"x" * 200, max_bytes=100)


def test_rejects_unknown_type(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        extract_document(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_document(tmp_path / "missing.pdf")


def test_blank_pdf_returns_no_pages(tmp_path: Path) -> None:
    """A page with no text is dropped, so we never cite an empty page."""
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)

    assert extract_document(path) == []


def test_malformed_pdf_raises_corrupted_error(tmp_path: Path) -> None:
    path = tmp_path / "malformed.pdf"
    path.write_bytes(b"%PDF-1.4\nnot-valid-pdf-objects")
    with pytest.raises(CorruptedDocumentError):
        extract_document(path)


def test_multipage_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    path = create_text_pdf(
        tmp_path / "sample.pdf",
        ["First page content.", "Second page content."],
    )
    pages = extract_document(path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "First page" in pages[0].text
    assert pages[1].page_number == 2
    assert "Second page" in pages[1].text


def test_validate_upload_and_stable_document_id() -> None:
    assert validate_upload("doc.pdf", b"1234", max_bytes=100) == "pdf"
    assert compute_document_id(b"abc") == compute_document_id(b"abc")
    with pytest.raises(DocumentValidationError, match="empty"):
        validate_upload("doc.txt", b"", max_bytes=100)
    with pytest.raises(DocumentValidationError, match="maximum"):
        validate_upload("doc.txt", b"x" * 200, max_bytes=100)
