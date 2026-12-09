"""Shared retrieval types and constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class RetrievalMode(str, Enum):
    """Supported retrieval strategies."""

    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass
class RetrievedChunk:
    """One retrieved passage with complete citation metadata and ranking scores."""

    chunk_id: str
    document_id: str
    file_name: str
    file_type: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    retrieval_mode: str
    upload_timestamp: str = ""
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalResult:
    """Output from the unified RetrievalEngine."""

    query: str
    mode: str
    chunks: list[RetrievedChunk]
    latency_ms: float
    candidate_count: int
