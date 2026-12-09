from pathlib import Path

from docintel.ingest.chunk import ChunkRecord
from docintel.vectorstore.chroma_store import ChromaVectorStore
from tests.conftest import FakeEmbedder


def _sample_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="doc1_p0001_c0000",
            document_id="doc1",
            file_name="kyc.pdf",
            file_type="pdf",
            page_number=1,
            chunk_index=0,
            text="Know Your Customer policy requires customer identification and verification.",
            token_count=10,
            upload_timestamp="2026-01-01T00:00:00Z",
        ),
        ChunkRecord(
            chunk_id="doc2_p0003_c0000",
            document_id="doc2",
            file_name="other.txt",
            file_type="txt",
            page_number=3,
            chunk_index=0,
            text="Cash threshold reporting applies above Rupees ten lakh.",
            token_count=8,
            upload_timestamp="2026-01-01T00:00:00Z",
        ),
    ]


def test_chroma_persistence_filtering_and_deletion(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    embedder = FakeEmbedder()
    chunks = _sample_chunks()
    vecs = embedder.embed_texts([c.text for c in chunks])

    store = ChromaVectorStore(chroma_dir)
    assert store.upsert_chunks(chunks, vecs) == 2
    assert store.count() == 2
    assert store.has_document("doc1") is True
    assert store.has_document("missing") is False

    # Restart simulation: re-open from disk
    reopened = ChromaVectorStore(chroma_dir)
    assert reopened.count() == 2

    # Metadata filter
    q_vec = embedder.embed_query("customer verification")
    filtered = reopened.query(q_vec, top_k=5, document_ids=["doc2"])
    assert len(filtered) == 1
    assert filtered[0].metadata["document_id"] == "doc2"
    assert filtered[0].metadata["page_number"] == 3

    # Delete doc1
    reopened.delete_document("doc1")
    assert reopened.count() == 1
    assert reopened.has_document("doc1") is False


def test_chroma_recovers_from_corrupted_store(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir(parents=True)
    # Create a corrupted sqlite3 header file where Chroma keeps its DB
    (chroma_dir / "chroma.sqlite3").write_bytes(b"not a valid sqlite database")

    store = ChromaVectorStore(chroma_dir)
    assert store.recovered_from_corruption is True
    assert store.count() == 0
