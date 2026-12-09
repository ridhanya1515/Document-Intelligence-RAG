"""Mode 2: Lexical keyword retrieval using BM25Okapi."""

from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from docintel.ingest.chunk import ChunkRecord
from docintel.retrieval.types import RetrievalMode, RetrievedChunk

_COMMA_IN_NUMBER_RE = re.compile(r"(?<=\d),(?=\d)")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Normalize regulatory numbers (e.g., 50,000 -> 50000) and tokenize."""
    if not text:
        return []
    normalized = _COMMA_IN_NUMBER_RE.sub("", text.lower())
    return _TOKEN_RE.findall(normalized)


class BM25Retriever:
    """In-memory BM25 index backed by persisted ChunkRecords."""

    def __init__(self, chunks: Sequence[ChunkRecord] | None = None) -> None:
        self._chunks: list[ChunkRecord] = []
        self._bm25: BM25Okapi | None = None
        if chunks:
            self.index_chunks(chunks)

    @property
    def size(self) -> int:
        return len(self._chunks)

    def index_chunks(self, chunks: Sequence[ChunkRecord]) -> None:
        """Rebuild the BM25 index from a sequence of ChunkRecords."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return
        tokenized = [tokenize_for_bm25(c.text) for c in self._chunks]
        # Ensure non-empty token lists for BM25 stability
        tokenized = [toks if toks else ["_empty_"] for toks in tokenized]
        self._bm25 = BM25Okapi(tokenized)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip() or top_k <= 0:
            return []
        if not self._chunks or self._bm25 is None:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        allowed_docs = set(document_ids) if document_ids else None

        scored_indices: list[tuple[int, float]] = []
        for idx, score in enumerate(scores):
            if score <= 0.0:
                continue
            if allowed_docs is not None and self._chunks[idx].document_id not in allowed_docs:
                continue
            scored_indices.append((idx, float(score)))

        scored_indices.sort(key=lambda item: item[1], reverse=True)

        seen_ids: set[str] = set()
        results: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(scored_indices, start=1):
            chunk = self._chunks[idx]
            if chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(chunk.chunk_id)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    file_name=chunk.file_name,
                    file_type=chunk.file_type,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=score,
                    retrieval_mode=RetrievalMode.BM25.value,
                    upload_timestamp=chunk.upload_timestamp,
                    bm25_rank=rank,
                )
            )
            if len(results) >= top_k:
                break
        return results
