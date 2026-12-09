"""Mode 3: Hybrid retrieval combining Dense and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

from docintel.retrieval.bm25 import BM25Retriever
from docintel.retrieval.dense import DenseRetriever
from docintel.retrieval.rrf import reciprocal_rank_fusion
from docintel.retrieval.types import RetrievalMode, RetrievedChunk


class HybridRetriever:
    """Combine dense semantic results and BM25 lexical results with RRF."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
        min_candidates: int = 15,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier
        self.min_candidates = min_candidates

    def retrieve_candidates(
        self,
        query: str,
        *,
        candidate_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        dense_hits = self.dense_retriever.retrieve(
            query, top_k=candidate_k, document_ids=document_ids
        )
        bm25_hits = self.bm25_retriever.retrieve(
            query, top_k=candidate_k, document_ids=document_ids
        )
        return reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            k=self.rrf_k,
            mode_label=RetrievalMode.HYBRID.value,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip() or top_k <= 0:
            return []
        candidate_k = max(top_k * self.candidate_multiplier, self.min_candidates)
        fused = self.retrieve_candidates(
            query, candidate_k=candidate_k, document_ids=document_ids
        )
        return fused[:top_k]
