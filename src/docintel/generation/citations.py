"""Citation builder and anti-hallucination validator."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from docintel.config import REFUSAL_TEXT
from docintel.retrieval.types import RetrievedChunk

_PAGE_MENTION_RE = re.compile(r"\bpage\s+(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Citation:
    """Validated source citation pointing strictly to a retrieved chunk."""

    document_id: str
    file_name: str
    page_number: int
    chunk_id: str
    passage: str
    score: float

    def format_label(self) -> str:
        return f"{self.file_name} — Page {self.page_number}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["label"] = self.format_label()
        return data


@dataclass(frozen=True)
class CitationValidationResult:
    """Outcome of validating generated citations against retrieved passages."""

    citations: list[Citation]
    rejected_indices: list[int]
    fabricated_page_mentions: list[int]
    is_valid: bool


def _lexical_overlap_score(answer: str, passage: str) -> int:
    ans_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", answer.lower())}
    pas_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", passage.lower())}
    return len(ans_tokens & pas_tokens)


def validate_and_build_citations(
    *,
    answer: str,
    cited_indices: Sequence[int],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> CitationValidationResult:
    """Build verified citations strictly from retrieved chunks.

    Rejects any index outside 1..len(retrieved_chunks) and checks for any
    inline page numbers mentioned in the answer that do not exist in
    retrieved chunks.
    """
    stripped = answer.strip()
    if not stripped or stripped == REFUSAL_TEXT or not retrieved_chunks:
        return CitationValidationResult(
            citations=[],
            rejected_indices=list(cited_indices),
            fabricated_page_mentions=[],
            is_valid=True,
        )

    valid_chunks_by_index = {idx: chunk for idx, chunk in enumerate(retrieved_chunks, start=1)}
    retrieved_pages = {chunk.page_number for chunk in retrieved_chunks}

    rejected_indices: list[int] = []
    chosen_chunks: list[RetrievedChunk] = []
    seen_chunk_ids: set[str] = set()

    for idx in cited_indices:
        chunk = valid_chunks_by_index.get(idx)
        if chunk is None:
            rejected_indices.append(idx)
            continue
        if chunk.chunk_id not in seen_chunk_ids:
            seen_chunk_ids.add(chunk.chunk_id)
            chosen_chunks.append(chunk)

    # If the model omitted valid cited_indices on a non-refusal answer, ground to best matching retrieved chunk(s)
    if not chosen_chunks:
        scored = sorted(
            retrieved_chunks,
            key=lambda c: (_lexical_overlap_score(stripped, c.text), c.score),
            reverse=True,
        )
        for chunk in scored[:2]:
            if chunk.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk.chunk_id)
                chosen_chunks.append(chunk)

    # Deduplicate by (file_name, page_number) while keeping the highest-ranked passage for that page
    citations: list[Citation] = []
    seen_file_pages: set[tuple[str, int]] = set()
    for chunk in chosen_chunks:
        key = (chunk.file_name, chunk.page_number)
        if key in seen_file_pages:
            continue
        seen_file_pages.add(key)
        citations.append(
            Citation(
                document_id=chunk.document_id,
                file_name=chunk.file_name,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                passage=chunk.text,
                score=round(float(chunk.score), 4),
            )
        )

    mentioned_pages = [int(p) for p in _PAGE_MENTION_RE.findall(stripped)]
    fabricated_pages = [p for p in mentioned_pages if p not in retrieved_pages]

    is_valid = len(rejected_indices) == 0 and len(fabricated_pages) == 0 and len(citations) > 0
    return CitationValidationResult(
        citations=citations,
        rejected_indices=rejected_indices,
        fabricated_page_mentions=fabricated_pages,
        is_valid=is_valid,
    )
