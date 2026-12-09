"""Four-mode retrieval engine: dense, BM25, hybrid (RRF), and hybrid + rerank."""

from docintel.retrieval.bm25 import BM25Retriever, tokenize_for_bm25
from docintel.retrieval.dense import DenseRetriever
from docintel.retrieval.engine import RetrievalEngine
from docintel.retrieval.hybrid import HybridRetriever
from docintel.retrieval.rerank import CrossEncoderReranker, HybridRerankRetriever, PairScorer
from docintel.retrieval.rrf import reciprocal_rank_fusion
from docintel.retrieval.types import RetrievalMode, RetrievalResult, RetrievedChunk

__all__ = [
    "BM25Retriever",
    "CrossEncoderReranker",
    "DenseRetriever",
    "HybridRerankRetriever",
    "HybridRetriever",
    "PairScorer",
    "RetrievalEngine",
    "RetrievalMode",
    "RetrievalResult",
    "RetrievedChunk",
    "reciprocal_rank_fusion",
    "tokenize_for_bm25",
]
