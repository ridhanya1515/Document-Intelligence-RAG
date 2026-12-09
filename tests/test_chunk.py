import pytest

from docintel.ingest.chunk import chunk_pages, count_tokens, split_sentences
from docintel.ingest.extract import PageText


def test_split_sentences_preserves_regulatory_abbreviations() -> None:
    text = (
        "Master Direction No. 81 dated Feb. 25, 2016 applies to banks. "
        "Customers must submit Rs. 50,000 threshold declarations under Sec. 12."
    )
    sentences = split_sentences(text)
    assert len(sentences) == 2
    assert "No. 81" in sentences[0]
    assert "Rs. 50,000" in sentences[1]


@pytest.mark.parametrize("chunk_size", [300, 500, 800])
def test_chunk_pages_respects_sizes_and_preserves_metadata(chunk_size: int) -> None:
    para = (
        "1. Customer Due Diligence\n"
        "Regulated Entities shall undertake Customer Due Diligence for every new account "
        "opened on or after February 25, 2016 under Master Direction DBR.AML.BC.No.81. "
    )
    long_page = "\n\n".join([para * 6 for _ in range(5)])
    pages = [
        PageText(file_name="rbi_kyc.pdf", page_number=4, text=long_page),
        PageText(file_name="rbi_kyc.pdf", page_number=5, text="Short page five text."),
    ]

    chunks_a = chunk_pages(
        pages,
        document_id="doc_1234",
        file_type="pdf",
        chunk_size=chunk_size,
        chunk_overlap=50,
        upload_timestamp="2026-01-01T00:00:00Z",
    )
    chunks_b = chunk_pages(
        pages,
        document_id="doc_1234",
        file_type="pdf",
        chunk_size=chunk_size,
        chunk_overlap=50,
        upload_timestamp="2026-01-01T00:00:00Z",
    )

    # Reproducible
    assert chunks_a == chunks_b
    assert len(chunks_a) >= 2
    for idx, ch in enumerate(chunks_a):
        assert ch.document_id == "doc_1234"
        assert ch.file_name == "rbi_kyc.pdf"
        assert ch.file_type == "pdf"
        assert ch.chunk_index == idx
        assert ch.text.strip() != ""
        assert ch.token_count == count_tokens(ch.text)
        assert ch.token_count <= chunk_size
        assert ch.upload_timestamp == "2026-01-01T00:00:00Z"

    # Last chunk belongs to page 5
    assert chunks_a[-1].page_number == 5
    assert "Short page five text." in chunks_a[-1].text


def test_chunk_pages_overlap_carries_context_within_page() -> None:
    sentences = [f"Sentence number {i} specifies KYC verification rule {i}." for i in range(1, 25)]
    text = " ".join(sentences)
    pages = [PageText(file_name="kyc.txt", page_number=1, text=text)]
    chunks = chunk_pages(
        pages,
        document_id="doc_ov",
        file_type="txt",
        chunk_size=80,
        chunk_overlap=25,
    )
    assert len(chunks) >= 2
    # Check overlap: tail sentence of chunk 0 appears at start of chunk 1
    last_sent_of_first = chunks[0].text.split(".")[-2].strip()
    assert last_sent_of_first in chunks[1].text


def test_chunk_pages_rejects_invalid_overlap() -> None:
    pages = [PageText(file_name="a.txt", page_number=1, text="hello world")]
    with pytest.raises(ValueError):
        chunk_pages(pages, document_id="d", file_type="txt", chunk_size=100, chunk_overlap=100)
