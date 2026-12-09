"""Shared deterministic test doubles and fixtures for fast offline testing."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

import pytest
from pypdf import PdfWriter

from docintel.config import REFUSAL_TEXT, Settings
from docintel.generation.gemini_client import LLMGenerationResult, TokenUsage
from docintel.runtime import AppServices, build_services


class FakeEmbedder:
    """Deterministic bag-of-trigrams/words embedder (32-dim) requiring zero downloads."""

    model_name = "fake-mini-embedder"

    @property
    def dimension(self) -> int:
        return 32

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * 32
        tokens = [t.strip(".,!?;:\"'()[]{}").lower() for t in text.split() if t.strip()]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = digest[0] % 32
            sign = 1.0 if (digest[1] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class FakeScorer:
    """Deterministic lexical overlap cross-encoder double."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, doc in pairs:
            q_words = {w.lower().strip(".,?!") for w in query.split() if len(w) > 2}
            d_words = {w.lower().strip(".,?!") for w in doc.split() if len(w) > 2}
            overlap = len(q_words & d_words)
            scores.append(float(overlap) + 0.01 * min(len(doc), 100))
        return scores


class FakeLLMClient:
    """Mock LLM client returning deterministic grounded or refusal responses."""

    def __init__(self, *, configured: bool = True, force_refusal: bool = False) -> None:
        self.is_configured = configured
        self.force_refusal = force_refusal
        self.calls: list[dict[str, str]] = []

    def generate_grounded_answer(
        self, *, system_prompt: str, user_prompt: str
    ) -> LLMGenerationResult:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if self.force_refusal or "unknown_topic_xyz" in user_prompt.lower():
            return LLMGenerationResult(
                answer=REFUSAL_TEXT,
                is_answerable=False,
                cited_indices=[],
                token_usage=TokenUsage(prompt_tokens=120, output_tokens=12, total_tokens=132),
                latency_ms=15.0,
            )
        return LLMGenerationResult(
            answer="KYC stands for Know Your Customer and is used to verify customer identity.",
            is_answerable=True,
            cited_indices=[1],
            token_usage=TokenUsage(prompt_tokens=150, output_tokens=24, total_tokens=174),
            latency_ms=18.5,
        )

    def rewrite_query(self, prompt: str) -> str:
        # Extract Follow-up Question line if present and append KYC context
        for line in prompt.splitlines():
            if line.startswith("Follow-up Question:"):
                q = line.split(":", 1)[1].strip().rstrip("?")
                return f"{q} for KYC?"
        return "What documents are required for KYC?"


def create_text_pdf(path: Path, pages_text: list[str]) -> Path:
    """Create a multi-page valid PDF with extractable text using ReportLab-free raw PDF stream or pypdf."""
    # pypdf alone doesn't draw text without fonts, so build a tiny valid PDF 1.4 with Type1 Helvetica!
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"<< /Type /Catalog /Pages 2 0 R >>")
    assert catalog_id == 1
    pages_placeholder_idx = add_obj(b"")  # placeholder for /Pages (2 0 obj)
    assert pages_placeholder_idx == 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in pages_text:
        escaped = (
            text.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        lines = escaped.splitlines() or [""]
        cmds = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for i, ln in enumerate(lines):
            if i == 0:
                cmds.append(f"({ln}) Tj")
            else:
                cmds.append(f"T* ({ln}) Tj")
        cmds.append("ET")
        stream_data = "\n".join(cmds).encode("latin-1", errors="replace")
        content_id = add_obj(
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode(
                "ascii"
            )
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(bytes(buf))
    return path


@pytest.fixture
def fake_services(tmp_path: Path) -> AppServices:
    settings = Settings(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        chroma_dir=tmp_path / "chroma",
        sqlite_db_path=tmp_path / "docintel.db",
        eval_dir=tmp_path / "eval_results",
        gemini_api_key="fake-test-key",
        gemini_model="gemini-2.5-flash",
    )
    return build_services(
        settings,
        embedder=FakeEmbedder(),
        reranker_scorer=FakeScorer(),
        llm_client=FakeLLMClient(),
    )
