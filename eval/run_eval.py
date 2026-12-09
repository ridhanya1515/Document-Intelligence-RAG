"""Comprehensive RAG Evaluation Runner (Retrieval 4x3 Matrix + E2E Gemini QA).

Evaluates:
  - Modes: dense, bm25, hybrid, hybrid_rerank
  - Chunk sizes: 300, 500, 800 tokens
  - Metrics: Recall@3, Recall@5, Recall@10, MRR, retrieval/generation/total latency,
             citation accuracy, grounding faithfulness, refusal rate, token usage.

Saves CSV, JSON, and matplotlib PNG charts under eval/results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docintel.config import RAW_DIR, REFUSAL_TEXT, Settings, get_settings  # noqa: E402
from docintel.generation.gemini_client import (  # noqa: E402
    GeminiClient,
    GeminiConfigurationError,
    GeminiGenerationError,
)
from docintel.generation.rag_pipeline import RAGPipeline  # noqa: E402
from docintel.ingest.chunk import chunk_pages  # noqa: E402
from docintel.ingest.extract import compute_document_id, extract_document  # noqa: E402
from docintel.retrieval.bm25 import BM25Retriever  # noqa: E402
from docintel.retrieval.dense import DenseRetriever  # noqa: E402
from docintel.retrieval.engine import RetrievalEngine  # noqa: E402
from docintel.retrieval.rerank import CrossEncoderReranker  # noqa: E402
from docintel.retrieval.types import RetrievalMode  # noqa: E402
from docintel.vectorstore.chroma_store import ChromaVectorStore  # noqa: E402
from docintel.vectorstore.embeddings import EmbeddingService  # noqa: E402

MODES = [
    RetrievalMode.DENSE.value,
    RetrievalMode.BM25.value,
    RetrievalMode.HYBRID.value,
    RetrievalMode.HYBRID_RERANK.value,
]
CHUNK_SIZES = [300, 500, 800]


@dataclass
class GoldenQuestion:
    id: str
    question: str
    category: str
    answerable: bool
    expected_pages: list[int]
    expected_answer: str
    expected_evidence: str


def load_golden_dataset(path: Path) -> list[GoldenQuestion]:
    questions: list[GoldenQuestion] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        questions.append(
            GoldenQuestion(
                id=raw["id"],
                question=raw["question"],
                category=raw["category"],
                answerable=bool(raw["answerable"]),
                expected_pages=[int(p) for p in raw.get("expected_pages", [])],
                expected_answer=raw.get("expected_answer", ""),
                expected_evidence=raw.get("expected_evidence", ""),
            )
        )
    return questions


def compute_lexical_faithfulness(answer: str, cited_passages: list[str]) -> float:
    """Measure deterministic grounding: fraction of content/numeric tokens in cited text."""
    if not answer or answer.strip() == REFUSAL_TEXT:
        return 1.0
    if not cited_passages:
        return 0.0
    stopwords = {
        "the", "and", "for", "that", "with", "from", "this", "are", "was", "were",
        "have", "has", "had", "not", "but", "can", "may", "shall", "will", "must",
        "under", "per", "any", "all", "such", "into", "their", "they", "which",
        "when", "where", "who", "what", "than", "more", "within", "other", "also",
    }
    ans_tokens = [
        t for t in re.findall(r"[a-z0-9]{3,}", answer.lower()) if t not in stopwords
    ]
    if not ans_tokens:
        return 1.0
    context_tokens = set(
        re.findall(r"[a-z0-9]{3,}", " ".join(cited_passages).lower())
    )
    hits = sum(1 for t in ans_tokens if t in context_tokens)
    return round(hits / len(ans_tokens), 4)


def run_retrieval_sweep(
    *,
    pdf_path: Path,
    questions: list[GoldenQuestion],
    embedder: EmbeddingService,
    reranker: CrossEncoderReranker,
    chunk_sizes: list[int],
    modes: list[str],
    chunk_overlap: int = 50,
    rrf_k: int = 60,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all (chunk_size x retrieval_mode) combinations over answerable questions."""
    content = pdf_path.read_bytes()
    document_id = compute_document_id(content)
    pages = extract_document(pdf_path)
    answerable = [q for q in questions if q.answerable]

    summary_rows: list[dict[str, Any]] = []
    per_question_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="docintel_eval_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_root = Path(tmp_dir)

        for chunk_size in chunk_sizes:
            print(f"\n--- Building index for chunk_size={chunk_size} ---")
            chunks = chunk_pages(
                pages,
                document_id=document_id,
                file_type="pdf",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            embeddings = embedder.embed_texts([c.text for c in chunks], batch_size=32)

            chroma_dir = tmp_root / f"chroma_{chunk_size}"
            vector_store = ChromaVectorStore(
                persist_dir=chroma_dir,
                collection_name=f"eval_{chunk_size}",
            )
            vector_store.upsert_chunks(chunks, embeddings, batch_size=64)

            bm25 = BM25Retriever(chunks)
            dense = DenseRetriever(embedder=embedder, vector_store=vector_store)
            engine = RetrievalEngine.from_components(
                dense_retriever=dense,
                bm25_retriever=bm25,
                reranker=reranker,
                rrf_k=rrf_k,
                rerank_pool_size=15,
            )

            for mode in modes:
                r3_hits = 0
                r5_hits = 0
                r10_hits = 0
                rr_sum = 0.0
                latencies: list[float] = []

                for q in answerable:
                    res = engine.retrieve(q.question, mode=mode, top_k=10)
                    latencies.append(res.latency_ms)
                    retrieved_pages = [c.page_number for c in res.chunks]
                    expected_set = set(q.expected_pages)

                    hit3 = any(p in expected_set for p in retrieved_pages[:3])
                    hit5 = any(p in expected_set for p in retrieved_pages[:5])
                    hit10 = any(p in expected_set for p in retrieved_pages[:10])
                    if hit3:
                        r3_hits += 1
                    if hit5:
                        r5_hits += 1
                    if hit10:
                        r10_hits += 1

                    first_rank = None
                    for rank, p in enumerate(retrieved_pages[:10], start=1):
                        if p in expected_set:
                            first_rank = rank
                            break
                    rr = (1.0 / first_rank) if first_rank is not None else 0.0
                    rr_sum += rr

                    per_question_rows.append(
                        {
                            "question_id": q.id,
                            "category": q.category,
                            "chunk_size": chunk_size,
                            "mode": mode,
                            "expected_pages": q.expected_pages,
                            "retrieved_pages_top10": retrieved_pages[:10],
                            "hit_at_3": hit3,
                            "hit_at_5": hit5,
                            "hit_at_10": hit10,
                            "reciprocal_rank": round(rr, 4),
                            "latency_ms": res.latency_ms,
                        }
                    )

                n = len(answerable)
                sorted_lat = sorted(latencies)
                p95_idx = min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1)
                row = {
                    "chunk_size": chunk_size,
                    "chunk_count": len(chunks),
                    "mode": mode,
                    "num_questions": n,
                    "recall_at_3": round(r3_hits / n, 4),
                    "recall_at_5": round(r5_hits / n, 4),
                    "recall_at_10": round(r10_hits / n, 4),
                    "mrr": round(rr_sum / n, 4),
                    "avg_retrieval_latency_ms": round(statistics.mean(latencies), 2),
                    "p95_retrieval_latency_ms": round(sorted_lat[p95_idx], 2),
                }
                summary_rows.append(row)
                print(
                    f"chunk={chunk_size} mode={mode:14s} | R@3={row['recall_at_3']:.3f} "
                    f"R@5={row['recall_at_5']:.3f} R@10={row['recall_at_10']:.3f} "
                    f"MRR={row['mrr']:.3f} avg_lat={row['avg_retrieval_latency_ms']}ms"
                )

    return summary_rows, per_question_rows


def run_e2e_generation_eval(
    *,
    pdf_path: Path,
    questions: list[GoldenQuestion],
    embedder: EmbeddingService,
    reranker: CrossEncoderReranker,
    settings: Settings,
    mode: str = "hybrid_rerank",
    chunk_size: int = 500,
    top_k: int = 5,
    max_questions: int | None = None,
    delay_seconds: float = 0.5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run end-to-end RAG evaluation with live Gemini generation on verified questions."""
    llm = GeminiClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=3,
        base_backoff_seconds=2.0,
    )
    if not llm.is_configured:
        return {
            "status": "skipped",
            "reason": "GEMINI_API_KEY not configured",
        }, []

    content = pdf_path.read_bytes()
    document_id = compute_document_id(content)
    pages = extract_document(pdf_path)
    chunks = chunk_pages(
        pages,
        document_id=document_id,
        file_type="pdf",
        chunk_size=chunk_size,
        chunk_overlap=50,
    )
    embeddings = embedder.embed_texts([c.text for c in chunks], batch_size=32)

    subset = questions[:max_questions] if max_questions else questions
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="docintel_e2e_", ignore_cleanup_errors=True) as tmp_dir:
        vector_store = ChromaVectorStore(
            persist_dir=Path(tmp_dir) / "chroma",
            collection_name="e2e_eval",
        )
        vector_store.upsert_chunks(chunks, embeddings, batch_size=64)
        bm25 = BM25Retriever(chunks)
        dense = DenseRetriever(embedder=embedder, vector_store=vector_store)
        engine = RetrievalEngine.from_components(
            dense_retriever=dense,
            bm25_retriever=bm25,
            reranker=reranker,
            rrf_k=settings.rrf_k,
            rerank_pool_size=15,
        )
        pipeline = RAGPipeline(retrieval_engine=engine, llm_client=llm)

        for idx, q in enumerate(subset, start=1):
            try:
                resp = pipeline.ask(q.question, mode=mode, top_k=top_k)
                cited_pages = [c.page_number for c in resp.citations]
                retrieved_pages = [c.page_number for c in resp.retrieved_chunks]
                expected_set = set(q.expected_pages)

                if q.answerable:
                    citation_correct = (
                        not resp.refused
                        and len(cited_pages) > 0
                        and any(p in expected_set for p in cited_pages)
                        and (resp.citation_validation.is_valid if resp.citation_validation else True)
                    )
                    faithfulness = (
                        0.0
                        if resp.refused
                        else compute_lexical_faithfulness(
                            resp.answer, [c.passage for c in resp.citations]
                        )
                    )
                else:
                    citation_correct = resp.refused and resp.answer == REFUSAL_TEXT
                    faithfulness = 1.0 if resp.refused else 0.0

                results.append(
                    {
                        "id": q.id,
                        "category": q.category,
                        "answerable": q.answerable,
                        "question": q.question,
                        "expected_answer": q.expected_answer,
                        "actual_answer": resp.answer,
                        "expected_pages": q.expected_pages,
                        "retrieved_pages": retrieved_pages,
                        "cited_pages": cited_pages,
                        "refused": resp.refused,
                        "citation_correct": citation_correct,
                        "faithfulness_score": faithfulness,
                        "retrieval_latency_ms": resp.retrieval_latency_ms,
                        "generation_latency_ms": resp.generation_latency_ms,
                        "total_latency_ms": resp.total_latency_ms,
                        "prompt_tokens": resp.token_usage.prompt_tokens,
                        "output_tokens": resp.token_usage.output_tokens,
                        "total_tokens": resp.token_usage.total_tokens,
                        "error": None,
                    }
                )
                print(
                    f"[E2E {idx}/{len(subset)}] {q.id} ({q.category}) "
                    f"refused={resp.refused} cit_ok={citation_correct} "
                    f"faith={faithfulness:.2f} tot={resp.total_latency_ms}ms"
                )
            except (GeminiConfigurationError, GeminiGenerationError) as exc:
                results.append(
                    {
                        "id": q.id,
                        "category": q.category,
                        "answerable": q.answerable,
                        "question": q.question,
                        "expected_answer": q.expected_answer,
                        "actual_answer": "",
                        "expected_pages": q.expected_pages,
                        "retrieved_pages": [],
                        "cited_pages": [],
                        "refused": False,
                        "citation_correct": False,
                        "faithfulness_score": None,
                        "retrieval_latency_ms": None,
                        "generation_latency_ms": None,
                        "total_latency_ms": None,
                        "prompt_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "error": str(exc),
                    }
                )
                print(f"[E2E {idx}/{len(subset)}] {q.id} ERROR: {exc}")

            if delay_seconds > 0 and idx < len(subset):
                time.sleep(delay_seconds)

    completed = [r for r in results if r["error"] is None]
    ans_completed = [r for r in completed if r["answerable"]]
    unans_completed = [r for r in completed if not r["answerable"]]

    prompt_toks = [r["prompt_tokens"] for r in completed if r["prompt_tokens"] is not None]
    out_toks = [r["output_tokens"] for r in completed if r["output_tokens"] is not None]
    tot_toks = [r["total_tokens"] for r in completed if r["total_tokens"] is not None]

    summary = {
        "status": "completed",
        "model": llm.model,
        "mode": mode,
        "chunk_size": chunk_size,
        "top_k": top_k,
        "total_attempted": len(subset),
        "total_completed": len(completed),
        "total_errors": len(results) - len(completed),
        "citation_accuracy_answerable": round(
            sum(1 for r in ans_completed if r["citation_correct"]) / len(ans_completed), 4
        )
        if ans_completed
        else None,
        "avg_faithfulness_answerable": round(
            statistics.mean(r["faithfulness_score"] for r in ans_completed), 4
        )
        if ans_completed
        else None,
        "unanswerable_refusal_accuracy": round(
            sum(1 for r in unans_completed if r["refused"]) / len(unans_completed), 4
        )
        if unans_completed
        else None,
        "overall_refusal_rate": round(
            sum(1 for r in completed if r["refused"]) / len(completed), 4
        )
        if completed
        else None,
        "false_refusal_rate_answerable": round(
            sum(1 for r in ans_completed if r["refused"]) / len(ans_completed), 4
        )
        if ans_completed
        else None,
        "avg_retrieval_latency_ms": round(
            statistics.mean(r["retrieval_latency_ms"] for r in completed), 2
        )
        if completed
        else None,
        "avg_generation_latency_ms": round(
            statistics.mean(r["generation_latency_ms"] for r in completed), 2
        )
        if completed
        else None,
        "avg_total_latency_ms": round(
            statistics.mean(r["total_latency_ms"] for r in completed), 2
        )
        if completed
        else None,
        "total_prompt_tokens": sum(prompt_toks) if prompt_toks else None,
        "total_output_tokens": sum(out_toks) if out_toks else None,
        "total_tokens": sum(tot_toks) if tot_toks else None,
        "avg_tokens_per_query": round(statistics.mean(tot_toks), 1) if tot_toks else None,
        "estimated_api_cost_usd": "Unavailable (depends on Gemini API free vs paid billing tier)",
    }
    return summary, results


def generate_charts(summary_rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Create comparison charts for retrieval modes and chunk sizes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_labels = {
        "dense": "Dense",
        "bm25": "BM25",
        "hybrid": "Hybrid (RRF)",
        "hybrid_rerank": "Hybrid + Rerank",
    }

    # Chart 1: Retrieval metrics at chunk_size = 500
    rows_500 = [r for r in summary_rows if r["chunk_size"] == 500]
    if rows_500:
        rows_500.sort(key=lambda r: MODES.index(r["mode"]))
        labels = [mode_labels[r["mode"]] for r in rows_500]
        x = list(range(len(labels)))
        w = 0.2

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar([i - 1.5 * w for i in x], [r["recall_at_3"] for r in rows_500], w, label="Recall@3")
        ax.bar([i - 0.5 * w for i in x], [r["recall_at_5"] for r in rows_500], w, label="Recall@5")
        ax.bar([i + 0.5 * w for i in x], [r["recall_at_10"] for r in rows_500], w, label="Recall@10")
        ax.bar([i + 1.5 * w for i in x], [r["mrr"] for r in rows_500], w, label="MRR")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Retrieval Performance by Strategy (Chunk Size = 500 tokens, n=63)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "retrieval_recall_comparison.png", dpi=150)
        plt.close(fig)

    # Chart 2: Chunk size sensitivity (Recall@5 & MRR across 300, 500, 800)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for mode in MODES:
        mode_rows = sorted(
            [r for r in summary_rows if r["mode"] == mode],
            key=lambda r: r["chunk_size"],
        )
        if not mode_rows:
            continue
        cs = [r["chunk_size"] for r in mode_rows]
        axes[0].plot(cs, [r["recall_at_5"] for r in mode_rows], marker="o", label=mode_labels[mode])
        axes[1].plot(cs, [r["mrr"] for r in mode_rows], marker="s", label=mode_labels[mode])

    axes[0].set_title("Recall@5 vs Chunk Size")
    axes[0].set_xlabel("Chunk Size (tokens)")
    axes[0].set_ylabel("Recall@5")
    axes[0].set_xticks(CHUNK_SIZES)
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("MRR vs Chunk Size")
    axes[1].set_xlabel("Chunk Size (tokens)")
    axes[1].set_ylabel("MRR")
    axes[1].set_xticks(CHUNK_SIZES)
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "chunk_size_comparison.png", dpi=150)
    plt.close(fig)

    # Chart 3: Average Retrieval Latency at chunk_size = 500
    if rows_500:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = [mode_labels[r["mode"]] for r in rows_500]
        lats = [r["avg_retrieval_latency_ms"] for r in rows_500]
        bars = ax.bar(labels, lats, color=["#4C78A8", "#F58518", "#54A24B", "#E45756"])
        for bar, val in zip(bars, lats):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.1f} ms",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylabel("Average Latency (ms)")
        ax.set_title("Average Retrieval Latency by Mode (Chunk Size = 500 tokens)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "retrieval_latency_comparison.png", dpi=150)
        plt.close(fig)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Document Intelligence RAG evaluation.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "eval" / "dataset" / "rbi_kyc_golden.jsonl",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=RAW_DIR / "rbi_kyc_master_direction_2016.pdf",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "results")
    parser.add_argument("--run-generation", action="store_true")
    parser.add_argument("--max-gen-questions", type=int, default=None)
    parser.add_argument("--gen-delay", type=float, default=0.5)
    args = parser.parse_args()

    settings = get_settings()
    questions = load_golden_dataset(args.dataset)
    print(f"Loaded {len(questions)} golden questions from {args.dataset}")

    embedder = EmbeddingService(model_name=settings.embedding_model)
    reranker = CrossEncoderReranker(model_name=settings.cross_encoder_model)

    summary_rows, per_q_retrieval = run_retrieval_sweep(
        pdf_path=args.pdf,
        questions=questions,
        embedder=embedder,
        reranker=reranker,
        chunk_sizes=CHUNK_SIZES,
        modes=MODES,
        chunk_overlap=settings.default_chunk_overlap,
        rrf_k=settings.rrf_k,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary_rows, args.out_dir / "retrieval_comparison.csv")
    (args.out_dir / "retrieval_comparison.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
    (args.out_dir / "per_question_retrieval.json").write_text(
        json.dumps(per_q_retrieval, indent=2), encoding="utf-8"
    )
    generate_charts(summary_rows, args.out_dir)

    if args.run_generation:
        e2e_summary, e2e_rows = run_e2e_generation_eval(
            pdf_path=args.pdf,
            questions=questions,
            embedder=embedder,
            reranker=reranker,
            settings=settings,
            mode="hybrid_rerank",
            chunk_size=500,
            top_k=5,
            max_questions=args.max_gen_questions,
            delay_seconds=args.gen_delay,
        )
        (args.out_dir / "e2e_evaluation.json").write_text(
            json.dumps(e2e_summary, indent=2), encoding="utf-8"
        )
        (args.out_dir / "per_question_e2e.json").write_text(
            json.dumps(e2e_rows, indent=2), encoding="utf-8"
        )
        write_csv(e2e_rows, args.out_dir / "e2e_evaluation.csv")
        print("\n=== E2E Summary ===")
        print(json.dumps(e2e_summary, indent=2))


if __name__ == "__main__":
    main()
