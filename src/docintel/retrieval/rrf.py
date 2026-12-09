"""Reciprocal Rank Fusion (RRF) for merging ranked retrieval lists."""

from __future__ import annotations

from typing import Sequence

from docintel.retrieval.types import RetrievalMode, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    top_k: int | None = None,
    mode_label: str = RetrievalMode.HYBRID.value,
) -> list[RetrievedChunk]:
    """Combine multiple ranked lists via Reciprocal Rank Fusion.

    RRF score for chunk d: sum over lists L of 1 / (k + rank_L(d)),
    where rank_L(d) is 1-based.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive.")

    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            if item.chunk_id in seen_in_list:
                continue
            seen_in_list.add(item.chunk_id)
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + (1.0 / (k + rank))

            if item.chunk_id not in chunks_by_id:
                chunks_by_id[item.chunk_id] = RetrievedChunk(
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    file_name=item.file_name,
                    file_type=item.file_type,
                    page_number=item.page_number,
                    chunk_index=item.chunk_index,
                    text=item.text,
                    score=0.0,
                    retrieval_mode=mode_label,
                    upload_timestamp=item.upload_timestamp,
                    dense_rank=item.dense_rank,
                    bm25_rank=item.bm25_rank,
                )
            else:
                existing = chunks_by_id[item.chunk_id]
                if existing.dense_rank is None and item.dense_rank is not None:
                    existing.dense_rank = item.dense_rank
                if existing.bm25_rank is None and item.bm25_rank is not None:
                    existing.bm25_rank = item.bm25_rank

    ordered_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: (
            -fused_scores[cid],
            chunks_by_id[cid].page_number,
            chunks_by_id[cid].chunk_index,
            cid,
        ),
    )

    if top_k is not None and top_k >= 0:
        ordered_ids = ordered_ids[:top_k]

    results: list[RetrievedChunk] = []
    for cid in ordered_ids:
        chunk = chunks_by_id[cid]
        rrf_val = fused_scores[cid]
        chunk.score = rrf_val
        chunk.rrf_score = rrf_val
        results.append(chunk)
    return results
