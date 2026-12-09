"""Mode 4: Cross-Encoder reranking on top of Hybrid RRF candidates."""

from __future__ import annotations

import logging
from typing import Protocol, Sequence

from docintel.retrieval.hybrid import HybridRetriever
from docintel.retrieval.types import RetrievalMode, RetrievedChunk

logger = logging.getLogger(__name__)


class PairScorer(Protocol):
    """Protocol for cross-encoder scorers (real model or test double)."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        ...


class CrossEncoderReranker:
    """Lazy-loading CPU cross-encoder reranker preserving all citation metadata."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 384,
        scorer: PairScorer | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._scorer = scorer
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder model %s on %s", self.model_name, self.device)
            self._model = CrossEncoder(
                self.model_name, device=self.device, max_length=self.max_length
            )
        return self._model

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        if self._scorer is not None:
            return [float(s) for s in self._scorer.score_pairs(pairs)]
        model = self._load_model()
        scores = model.predict(
            list(pairs),
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip() or not candidates or top_k <= 0:
            return []

        pairs = [(query.strip(), chunk.text) for chunk in candidates]
        scores = self.score_pairs(pairs)

        reranked: list[RetrievedChunk] = []
        for chunk, raw_score in zip(candidates, scores):
            reranked.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    file_name=chunk.file_name,
                    file_type=chunk.file_type,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=float(raw_score),
                    retrieval_mode=RetrievalMode.HYBRID_RERANK.value,
                    upload_timestamp=chunk.upload_timestamp,
                    dense_rank=chunk.dense_rank,
                    bm25_rank=chunk.bm25_rank,
                    rrf_score=chunk.rrf_score,
                    rerank_score=float(raw_score),
                )
            )

        reranked.sort(key=lambda c: (-c.score, c.page_number, c.chunk_index, c.chunk_id))
        return reranked[:top_k]


class HybridRerankRetriever:
    """Retrieve with Hybrid RRF and rerank top candidates with CrossEncoder."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        rerank_pool_size: int = 15,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.rerank_pool_size = rerank_pool_size

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip() or top_k <= 0:
            return []
        pool_k = max(top_k, self.rerank_pool_size)
        candidates = self.hybrid_retriever.retrieve_candidates(
            query, candidate_k=pool_k, document_ids=document_ids
        )
        if not candidates:
            return []
        return self.reranker.rerank(query, candidates[:pool_k], top_k=top_k)
