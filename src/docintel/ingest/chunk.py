"""Deterministic, sentence-aware chunking with page-level citation metadata.

Supports configurable token budgets (e.g., 300, 500, 800 tokens) and
overlap while preserving headings, regulatory numbers/dates, and exact
1-based source page numbers.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable

from docintel.ingest.extract import PageText

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Common regulatory / English abbreviations where a trailing period should NOT split a sentence.
_ABBREV_RE = re.compile(
    r"(?:No|Nos|Sr|Sec|Para|Paras|Sub|Art|Cl|Fig|Dr|Mr|Mrs|Ms|Rs|Re|Ref|Cir|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|"
    r"Ltd|Pvt|Co|Inc|Corp|Dept|Govt|Reg|Vol|vs|etc|e\.g|i\.e|w\.e\.f|approx)\.$",
    re.IGNORECASE,
)

_HEADING_RE = re.compile(
    r"^(?:"
    r"CHAPTER\s+[IVXLC0-9]+.*|"
    r"PART\s+[A-Z0-9]+.*|"
    r"ANNEX(?:URE)?\s*[-–:]?\s*[IVXLC0-9A-Z]*.*|"
    r"SECTION\s+\d+.*|"
    r"\d+(?:\.\d+)*\s+[A-Z][^\n]{2,100}"
    r")$"
)


@dataclass(frozen=True)
class ChunkRecord:
    """One text chunk with complete citation and document metadata."""

    chunk_id: str
    document_id: str
    file_name: str
    file_type: str
    page_number: int
    chunk_index: int
    text: str
    token_count: int
    upload_timestamp: str

    def to_chroma_metadata(self) -> dict[str, str | int]:
        """Metadata stored alongside the embedding in ChromaDB."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "file_name": self.file_name,
            "file_type": self.file_type,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "upload_timestamp": self.upload_timestamp,
        }

    def to_dict(self) -> dict[str, str | int]:
        """Full dictionary representation including text."""
        return asdict(self)


def count_tokens(text: str) -> int:
    """Deterministic, offline token counter for chunk budgeting."""
    if not text or not text.strip():
        return 0
    return len(_TOKEN_RE.findall(text))


def is_heading(line: str) -> bool:
    """Return True if a standalone line looks like a regulatory section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False
    if _HEADING_RE.match(stripped):
        return True
    # Short uppercase lines with at least 3 alphabetic characters (e.g. "SHORT TITLE")
    alpha = [ch for ch in stripped if ch.isalpha()]
    if len(alpha) >= 3 and stripped.isupper() and not stripped.endswith("."):
        return True
    return False


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking common regulatory abbreviations."""
    text = text.strip()
    if not text:
        return []

    sentences: list[str] = []
    start = 0
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if ch in ".!?" and (i + 1 == n or text[i + 1].isspace()):
            candidate = text[start : i + 1].strip()
            # Avoid splitting on abbreviations or numbered list markers like "1." or "(i)."
            words_in_cand = candidate.split()
            last_token = words_in_cand[-1] if words_in_cand else ""
            is_num_marker = len(words_in_cand) == 1 and bool(
                re.match(r"^(?:\d{1,3}|[ivxlc]{1,4}|[A-Za-z])\.$", last_token)
            )
            if ch == "." and (_ABBREV_RE.search(last_token) or is_num_marker):
                i += 1
                continue

            # Look ahead past whitespace to confirm next token starts naturally
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n:
                sentences.append(candidate)
                start = j
                i = j
                continue
        i += 1

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _split_oversized_unit(unit: str, chunk_size: int) -> list[str]:
    """Break a single oversized sentence/block into <= chunk_size token pieces."""
    if count_tokens(unit) <= chunk_size:
        return [unit]

    # Try splitting on single newlines first (useful for tables/lists)
    lines = [ln.strip() for ln in unit.split("\n") if ln.strip()]
    if len(lines) > 1:
        parts: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for ln in lines:
            ln_tokens = count_tokens(ln)
            if ln_tokens > chunk_size:
                if current:
                    parts.append("\n".join(current))
                    current = []
                    current_tokens = 0
                parts.extend(_split_by_words(ln, chunk_size))
            elif current and current_tokens + ln_tokens > chunk_size:
                parts.append("\n".join(current))
                current = [ln]
                current_tokens = ln_tokens
            else:
                current.append(ln)
                current_tokens += ln_tokens
        if current:
            parts.append("\n".join(current))
        return parts

    return _split_by_words(unit, chunk_size)


def _split_by_words(text: str, chunk_size: int) -> list[str]:
    """Word-level split fallback when a single sentence exceeds chunk_size."""
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and count_tokens(candidate) > chunk_size:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _page_to_units(page_text: str, chunk_size: int) -> list[str]:
    """Convert cleaned page text into heading-aware atomic semantic units."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", page_text) if p.strip()]
    merged_paragraphs: list[str] = []

    idx = 0
    while idx < len(paragraphs):
        para = paragraphs[idx]
        # Attach a standalone heading paragraph to the paragraph that follows it
        if is_heading(para) and idx + 1 < len(paragraphs):
            combined = f"{para}\n{paragraphs[idx + 1]}"
            if count_tokens(combined) <= chunk_size:
                merged_paragraphs.append(combined)
                idx += 2
                continue
        merged_paragraphs.append(para)
        idx += 1

    units: list[str] = []
    for para in merged_paragraphs:
        if count_tokens(para) <= chunk_size:
            units.append(para)
        else:
            for sent in split_sentences(para):
                units.extend(_split_oversized_unit(sent, chunk_size))
    return [u for u in units if u.strip()]


def chunk_pages(
    pages: Iterable[PageText],
    *,
    document_id: str,
    file_type: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    upload_timestamp: str | None = None,
) -> list[ChunkRecord]:
    """Chunk extracted pages into reproducible, metadata-preserving ChunkRecords."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    timestamp = upload_timestamp or datetime.now(timezone.utc).isoformat()
    records: list[ChunkRecord] = []
    global_chunk_index = 0

    for page in pages:
        cleaned_page = page.text.strip()
        if not cleaned_page:
            continue

        units = _page_to_units(cleaned_page, chunk_size=chunk_size)
        if not units:
            continue

        current_units: list[str] = []
        current_tokens = 0
        page_chunks: list[str] = []

        for unit in units:
            unit_tokens = count_tokens(unit)
            if current_units and current_tokens + unit_tokens > chunk_size:
                page_chunks.append("\n\n".join(current_units))
                # Build overlap from the tail of current_units, ensuring forward progress
                overlap_units: list[str] = []
                overlap_tokens = 0
                for prev in reversed(current_units[1:]):
                    prev_tokens = count_tokens(prev)
                    if overlap_tokens + prev_tokens <= chunk_overlap:
                        overlap_units.insert(0, prev)
                        overlap_tokens += prev_tokens
                    else:
                        break
                current_units = [*overlap_units, unit]
                current_tokens = sum(count_tokens(u) for u in current_units)
            else:
                current_units.append(unit)
                current_tokens += unit_tokens

        if current_units:
            page_chunks.append("\n\n".join(current_units))

        for chunk_text in page_chunks:
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue
            token_count = count_tokens(chunk_text)
            if token_count == 0:
                continue
            chunk_id = f"{document_id}_p{page.page_number:04d}_c{global_chunk_index:04d}"
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    file_name=page.file_name,
                    file_type=file_type,
                    page_number=page.page_number,
                    chunk_index=global_chunk_index,
                    text=chunk_text,
                    token_count=token_count,
                    upload_timestamp=timestamp,
                )
            )
            global_chunk_index += 1

    return records
