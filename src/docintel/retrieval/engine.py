"""Unified RetrievalEngine dispatching across all four retrieval strategies."""

from __future__ import annotations

import time

from docintel.retrieval.bm25 import BM25Retriever
from docintel.retrieval.dense import DenseRetriever
from docintel.retrieval.hybrid import HybridRetriever
from docintel.retrieval.rerank import CrossEncoderReranker, HybridRerankRetriever
from docintel.retrieval.types import RetrievalMode, RetrievalResult, RetrievedChunk


class RetrievalEngine:
    """Facade supporting dense, bm25, hybrid, and hybrid_rerank retrieval modes."""

    def __init__(
        self,
        *,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        hybrid_retriever: HybridRetriever,
        hybrid_rerank_retriever: HybridRerankRetriever,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = hybrid_retriever
        self.hybrid_rerank_retriever = hybrid_rerank_retriever

    @classmethod
    def from_components(
        cls,
        *,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        reranker: CrossEncoderReranker,
        rrf_k: int = 60,
        rerank_pool_size: int = 15,
    ) -> "RetrievalEngine":
        hybrid = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            rrf_k=rrf_k,
        )
        hybrid_rerank = HybridRerankRetriever(
            hybrid_retriever=hybrid,
            reranker=reranker,
            rerank_pool_size=rerank_pool_size,
        )
        return cls(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            hybrid_retriever=hybrid,
            hybrid_rerank_retriever=hybrid_rerank,
        )

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode | str = RetrievalMode.HYBRID_RERANK,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> RetrievalResult:
        normalized_mode = RetrievalMode(mode)
        t0 = time.perf_counter()

        chunks: list[RetrievedChunk]
        if normalized_mode == RetrievalMode.DENSE:
            chunks = self.dense_retriever.retrieve(
                query, top_k=top_k, document_ids=document_ids
            )
            candidate_count = len(chunks)
        elif normalized_mode == RetrievalMode.BM25:
            chunks = self.bm25_retriever.retrieve(
                query, top_k=top_k, document_ids=document_ids
            )
            candidate_count = len(chunks)
        elif normalized_mode == RetrievalMode.HYBRID:
            pool_k = max(top_k * self.hybrid_retriever.candidate_multiplier, self.hybrid_retriever.min_candidates)
            candidates = self.hybrid_retriever.retrieve_candidates(
                query, candidate_k=pool_k, document_ids=document_ids
            )
            candidate_count = len(candidates)
            chunks = candidates[:top_k]
        else:
            pool_k = max(top_k, self.hybrid_rerank_retriever.rerank_pool_size)
            candidates = self.hybrid_retriever.retrieve_candidates(
                query, candidate_k=max(pool_k, top_k * 2), document_ids=document_ids
            )
            candidate_count = len(candidates)
            chunks = (
                self.hybrid_rerank_retriever.reranker.rerank(
                    query, candidates[:pool_k], top_k=top_k
                )
                if candidates
                else []
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            query=query,
            mode=normalized_mode.value,
            chunks=chunks,
            latency_ms=round(elapsed_ms, 2),
            candidate_count=candidate_count,
        )
