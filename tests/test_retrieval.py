from pathlib import Path

from docintel.ingest.chunk import ChunkRecord
from docintel.retrieval.bm25 import BM25Retriever, tokenize_for_bm25
from docintel.retrieval.dense import DenseRetriever
from docintel.retrieval.engine import RetrievalEngine
from docintel.retrieval.rerank import CrossEncoderReranker
from docintel.retrieval.rrf import reciprocal_rank_fusion
from docintel.retrieval.types import RetrievalMode, RetrievedChunk
from docintel.vectorstore.chroma_store import ChromaVectorStore
from tests.conftest import FakeEmbedder, FakeScorer


def _make_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="d1_p0001_c0000",
            document_id="d1",
            file_name="rbi_kyc.pdf",
            file_type="pdf",
            page_number=1,
            chunk_index=0,
            text="Know Your Customer (KYC) Master Direction DBR.AML.BC.No.81 applies to Regulated Entities.",
            token_count=15,
            upload_timestamp="2026-01-01T00:00:00Z",
        ),
        ChunkRecord(
            chunk_id="d1_p0005_c0001",
            document_id="d1",
            file_name="rbi_kyc.pdf",
            file_type="pdf",
            page_number=5,
            chunk_index=1,
            text="Officially Valid Document (OVD) means passport, driving licence, Aadhaar, or voter ID.",
            token_count=15,
            upload_timestamp="2026-01-01T00:00:00Z",
        ),
        ChunkRecord(
            chunk_id="d2_p0002_c0000",
            document_id="d2",
            file_name="thresholds.txt",
            file_type="txt",
            page_number=2,
            chunk_index=0,
            text="Cash transactions exceeding Rs. 50,000 require PAN verification at the branch.",
            token_count=14,
            upload_timestamp="2026-01-01T00:00:00Z",
        ),
    ]


def test_bm25_tokenization_handles_commas_in_numbers() -> None:
    tokens = tokenize_for_bm25("Rs. 50,000 under DBR.AML.BC.No.81")
    assert "50000" in tokens
    assert "dbr" in tokens
    assert "81" in tokens


def test_reciprocal_rank_fusion_combines_and_deduplicates() -> None:
    c1 = RetrievedChunk("c1", "d1", "a.pdf", "pdf", 1, 0, "text1", 0.9, "dense", dense_rank=1)
    c2 = RetrievedChunk("c2", "d1", "a.pdf", "pdf", 2, 1, "text2", 0.8, "dense", dense_rank=2)
    b2 = RetrievedChunk("c2", "d1", "a.pdf", "pdf", 2, 1, "text2", 4.0, "bm25", bm25_rank=1)
    b3 = RetrievedChunk("c3", "d1", "a.pdf", "pdf", 3, 2, "text3", 2.0, "bm25", bm25_rank=2)

    fused = reciprocal_rank_fusion([[c1, c2], [b2, b3]], k=60, top_k=3)
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 1
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-9


def test_all_four_retrieval_modes_and_empty_handling(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    store = ChromaVectorStore(tmp_path / "chroma")
    bm25 = BM25Retriever()
    reranker = CrossEncoderReranker(scorer=FakeScorer())

    engine = RetrievalEngine.from_components(
        dense_retriever=DenseRetriever(embedder, store),
        bm25_retriever=bm25,
        reranker=reranker,
        rrf_k=60,
    )

    # Empty index returns [] across all 4 modes
    for mode in RetrievalMode:
        res = engine.retrieve("What is OVD?", mode=mode, top_k=5)
        assert res.chunks == []

    # Index sample chunks
    chunks = _make_chunks()
    store.upsert_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))
    bm25.index_chunks(chunks)

    for mode in RetrievalMode:
        res = engine.retrieve("Officially Valid Document OVD passport", mode=mode, top_k=2)
        assert len(res.chunks) >= 1
        assert res.chunks[0].file_name in {"rbi_kyc.pdf", "thresholds.txt"}
        assert res.mode == mode.value
        assert len({c.chunk_id for c in res.chunks}) == len(res.chunks)

    # Hybrid + rerank surfaces OVD chunk first and preserves metadata
    res_rr = engine.retrieve("Officially Valid Document passport", mode="hybrid_rerank", top_k=2)
    assert res_rr.chunks[0].chunk_id == "d1_p0005_c0001"
    assert res_rr.chunks[0].page_number == 5
    assert res_rr.chunks[0].rerank_score is not None

    # Document filtering works across modes
    res_filtered = engine.retrieve("KYC passport 50000", mode="hybrid_rerank", document_ids=["d2"])
    assert all(c.document_id == "d2" for c in res_filtered.chunks)
