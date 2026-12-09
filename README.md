# Document Intelligence RAG

A grounded, citation-verified **Document Intelligence Retrieval-Augmented Generation (RAG)** system implemented directly in modular Python (without LangChain or LlamaIndex), built for regulatory and technical PDF/TXT question answering with **4-mode retrieval**, **cross-encoder reranking**, **per-session SQLite conversation memory**, **FastAPI backend**, **Streamlit frontend**, **Docker Compose setup**, and **empirical evaluation**.

---

## 1. Project Overview

Document Intelligence RAG enables users to upload PDF and plain-text documents, index them into persistent vector and lexical stores, ask natural-language questions (including multi-turn follow-ups), switch dynamically between four retrieval strategies, and inspect every source citation down to the exact document name, 1-based page number, and retrieved passage.

When evidence is missing from the indexed documents, the pipeline strictly refuses with:

> `I could not find this in the documents`

---

## 2. Problem Statement

Long regulatory documents—such as the **107-page RBI Master Direction on Know Your Customer (KYC), 2016**—contain dense legal clauses, circular identifiers (`DBR.AML.BC.No.81/14.01.001/2015-16`), monetary thresholds (`Rs. 50,000`, `Rs. 1 lakh`), amendment dates, and annexure tables. Standard keyword search misses paraphrased concepts, while ungrounded LLMs fabricate rules or page numbers. This project solves that gap with deterministic page-scoped chunking, hybrid lexical + dense retrieval, cross-encoder reranking, and programmatic citation validation.

---

## 3. Objectives

- Build an end-to-end, explainable RAG pipeline from scratch in clean Python (`pypdf`, `SentenceTransformers`, `ChromaDB`, `rank_bm25`, `google-genai`, `FastAPI`, `Streamlit`, `SQLite`).
- Preserve exact 1-based page-level citation metadata across extraction, chunking, retrieval, reranking, and generation.
- Prevent fabricated citations and out-of-scope hallucinations through structured JSON grounding and verification.
- Support multi-turn follow-up questions via session-scoped query rewriting without polluting evidence with chat history.
- Benchmark retrieval modes and chunk sizes rigorously on a manually verified golden dataset and document real failure modes.
- Run smoothly on modest CPU hardware (**Intel 11th Gen i3 / 8 GB RAM / Windows 11**).

---

## 4. Features

- **Multi-Format Ingestion**: PDF (`pypdf`) and TXT extraction with extension/size validation, SHA-256 duplicate detection, malformed/encrypted PDF handling, and full document deletion across SQLite, ChromaDB, and BM25.
- **Regulatory-Aware Cleaning & Chunking**: Fixes broken cross-line hyphens (`regula-\ntion` → `regulation`) while keeping numeric ranges (`2024-\n25`), preserves headings and regulatory abbreviations (`No.`, `Rs.`, `Sec.`), and supports `300`, `500`, and `800` token chunk sizes with configurable overlap.
- **4 Selectable Retrieval Modes**:
  1. `dense`: Semantic search using `sentence-transformers/all-MiniLM-L6-v2` + persistent `ChromaDB`
  2. `bm25`: Lexical search using `rank_bm25` (`BM25Okapi`) with number normalization (`50,000` → `50000`)
  3. `hybrid`: Reciprocal Rank Fusion (`RRF_K = 60`) combining Dense and BM25
  4. `hybrid_rerank`: Hybrid RRF candidates reranked via `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Verified Citation Engine & Safe Refusal**: Maps Gemini's `cited_indices` strictly to retrieved metadata (`file_name — Page X`), rejects out-of-range indices, and flags unverified inline page references.
- **Prompt Injection Defense**: Wraps passages in `<passage>` XML boundaries and neutralizes instruction-override directives inside documents.
- **SQLite Conversation Memory**: Persistent sessions, ordered message history, and follow-up question rewriting.
- **Production-Style FastAPI + Streamlit UI**: Swagger OpenAPI docs (`/docs`), optional Bearer token auth (`DOCINTEL_API_TOKEN`), secret-redacting log filter, and interactive Streamlit interface.

---

## 5. Technology Stack

| Layer | Technology |
|---|---|
| Language & Runtime | Python 3.11 |
| LLM SDK | `google-genai` (`gemini-2.5-flash` / `gemini-3.5-flash-lite` automatic 404 fallback) |
| Embeddings & Reranking | `sentence-transformers` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`), CPU PyTorch |
| Vector Database | `chromadb` (`PersistentClient`, cosine distance, corruption pre-flight recovery) |
| Lexical Search | `rank_bm25` (`BM25Okapi`) |
| Relational Persistence | `sqlite3` (documents, chunks, sessions, messages) |
| Backend API | `FastAPI`, `Uvicorn`, `Pydantic v2` |
| Frontend UI | `Streamlit`, `httpx` |
| Evaluation & Charts | Custom harness (`eval/run_eval.py`), `matplotlib` |
| Testing & CI | `pytest`, GitHub Actions (`.github/workflows/ci.yml`) |
| Containerization | `Docker`, `Docker Compose` |

---

## 6. System Architecture & 7. Mermaid Diagram

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit UI<br/>(:8501)"]
    UI --> API["FastAPI Backend<br/>(:8000)"]

    subgraph Ingestion
        API --> ING["Ingestion Pipeline"]
        ING --> EXT["pypdf / TXT Extractor"]
        EXT --> CLN["Text Cleaner"]
        CLN --> CHK["Sentence-Aware Chunker"]
        CHK --> EMB["all-MiniLM-L6-v2<br/>(CPU)"]
    end

    EMB --> CHROMA[("ChromaDB<br/>Vectors + Metadata")]
    CHK --> SQLITE[("SQLite<br/>Docs, Chunks, Sessions")]

    subgraph Query_and_Generation
        API --> MEM["Conversation Manager<br/>(Follow-up Rewriter)"]
        MEM <--> SQLITE
        MEM --> RET["4-Mode Retrieval Engine"]
        RET <--> CHROMA
        RET <--> BM25["BM25 Index"]
        BM25 <--> SQLITE
        RET --> CE["Cross-Encoder Reranker"]
        CE --> PRM["Prompt Builder +<br/>Injection Guard"]
        PRM --> GEM["Gemini API<br/>(google-genai)"]
        GEM --> CIT["Citation Validator"]
        CIT --> API
    end
```

See [docs/architecture.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/architecture.md) and [docs/decisions.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/decisions.md) for detailed component notes and trade-offs.

---

## 8. RAG Pipeline Explanation

1. **Ingestion**: Uploaded PDFs/TXTs are validated (extension, 25 MB limit, non-empty, valid PDF structure), hashed via SHA-256 to prevent duplicate indexing, extracted 1-based page-by-page, cleaned, and split into non-empty chunks strictly within page boundaries.
2. **Indexing**: Chunks are embedded in batches of 32 (`all-MiniLM-L6-v2`, 384-dim normalized) into persistent ChromaDB and saved alongside document metadata in SQLite, triggering a BM25 index refresh.
3. **Query Understanding**: If `session_id` has prior turns and `needs_rewriting()` detects an elliptical/pronoun follow-up, `ConversationManager` rewrites the query into a standalone search query using history for intent only.
4. **4-Mode Retrieval**: `RetrievalEngine` dispatches to `dense`, `bm25`, `hybrid` (RRF), or `hybrid_rerank` (RRF top-15 reranked by cross-encoder).
5. **Grounded Generation & Citation Validation**: If 0 chunks are returned, the pipeline immediately refuses. Otherwise, Gemini generates structured JSON (`is_answerable`, `answer`, `cited_indices`) from `<passage>` blocks, and `validate_and_build_citations` binds citations strictly to retrieved chunk metadata.

---

## 9. Retrieval Strategy Comparison

| Mode | Signal | Strengths | CPU Latency (n=63, chunk=500) |
|---|---|---|---|
| `dense` | Cosine similarity (`all-MiniLM-L6-v2`) | Synonyms, conceptual paraphrasing | 29.97 ms |
| `bm25` | Term frequency / IDF (`BM25Okapi`) | Exact circular IDs, numbers (`50000`), acronyms | 1.14 ms |
| `hybrid` | RRF fusion of Dense + BM25 (`k=60`) | Combines semantic + exact keyword recall | 25.81 ms |
| `hybrid_rerank` | RRF candidates + `ms-marco-MiniLM-L-6-v2` | Highest top-k precision & MRR | 1554.70 ms |

---

## 10. Installation Instructions (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.11 virtual environment (if not already present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU-only PyTorch first (lightweight for 8GB RAM laptops)
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 3. Install project and development dependencies
pip install -e ".[dev]"
```

---

## 11. Environment Configuration

Copy `.env.example` to `.env` and set your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Key variables in `.env`:
- `GEMINI_API_KEY`: Your Google Gemini API key (never commit `.env` or share it).
- `GEMINI_MODEL`: Default `gemini-2.5-flash` (note: `GeminiClient` automatically falls back to `gemini-3.5-flash-lite` if a configured model returns 404 deprecation).
- `EMBEDDING_MODEL`: `sentence-transformers/all-MiniLM-L6-v2`
- `CROSS_ENCODER_MODEL`: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- `DOCINTEL_API_TOKEN`: Optional Bearer token for securing FastAPI endpoints in production.

---

## 12. Local Execution Instructions

### Optional: Pre-ingest the RBI KYC Master Direction PDF
```powershell
.\.venv\Scripts\python.exe scripts/ingest_corpus.py data/raw/rbi_kyc_master_direction_2016.pdf --chunk-size 500
```

### Start FastAPI Backend (Terminal 1)
```powershell
.\.venv\Scripts\uvicorn.exe docintel.api.app:app --host 0.0.0.0 --port 8000
```
- Swagger UI: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### Start Streamlit Frontend (Terminal 2)
```powershell
.\.venv\Scripts\streamlit.exe run src/docintel/ui/streamlit_app.py --server.port 8501
```
- Web UI: `http://localhost:8501`

### Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 13. Docker Execution Instructions

> Requires Docker Desktop running on Windows.

```powershell
# Build backend and frontend images
docker compose build

# Start both services in detached mode
docker compose up -d

# Verify health and running containers
docker compose ps
Invoke-RestMethod http://localhost:8000/health

# Stop services
docker compose down
```

See [docs/deployment.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/deployment.md) for cloud hosting preparation (Render / Railway).

---

## 14. API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, indexed doc/chunk counts, model & Gemini config status |
| `POST` | `/documents` | Upload & index `.pdf` or `.txt` (supports `chunk_size`, `chunk_overlap`, duplicate check) |
| `GET` | `/documents` | List all indexed documents and metadata |
| `DELETE` | `/documents/{document_id}` | Delete document from ChromaDB, SQLite, raw storage, and BM25 |
| `POST` | `/ask` | Ask a question (`dense`, `bm25`, `hybrid`, `hybrid_rerank`), returns answer, citations, passages, latencies, tokens |
| `GET` | `/sessions` | List conversation sessions |
| `POST` | `/sessions` | Create a new conversation session |
| `GET` | `/sessions/{session_id}/history` | Retrieve ordered turns for a session |
| `DELETE` | `/sessions/{session_id}` | Delete a session and its message history |

---

## 15. Evaluation Methodology

We constructed a **70-question manually verified golden dataset** ([rbi_kyc_golden.jsonl](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/dataset/rbi_kyc_golden.jsonl)) grounded in `rbi_kyc_master_direction_2016.pdf` (107 pages):
- **63 answerable questions** across `factual`, `multi_page`, `multi_chunk`, `numeric`, `date`, `similar_terminology`, and `table` (Annex IV) categories.
- **7 unanswerable questions (10%)** to measure safe refusal accuracy.
- Run `.\.venv\Scripts\python.exe eval/run_eval.py --run-generation` to reproduce all CSV, JSON, and PNG chart outputs under `eval/results/`.

---

## 16. Actual Evaluation Results

### Retrieval Comparison (63 Answerable Questions)

| Chunk Size | Mode | Recall@3 | Recall@5 | Recall@10 | MRR | Avg Latency |
|---|---|---|---|---|---|---|
| 300 | `dense` | 0.9048 | 0.9365 | 0.9365 | 0.7937 | 29.78 ms |
| 300 | `bm25` | 0.9365 | 0.9524 | 0.9524 | 0.8690 | 2.13 ms |
| 300 | `hybrid` | 0.9524 | 0.9683 | 1.0000 | 0.8762 | 46.15 ms |
| 300 | `hybrid_rerank` | **0.9683** | **0.9841** | **1.0000** | **0.9405** | 1488.23 ms |
| 500 | `dense` | 0.8413 | 0.8571 | 0.9206 | 0.7496 | 29.97 ms |
| 500 | `bm25` | 0.9206 | 0.9683 | 0.9683 | 0.8683 | 1.14 ms |
| 500 | `hybrid` | 0.8889 | 0.9048 | 0.9365 | 0.8286 | 25.81 ms |
| 500 | `hybrid_rerank` | 0.8730 | 0.9683 | 0.9841 | 0.8650 | 1554.70 ms |
| 800 | `dense` | 0.8413 | 0.8571 | 0.9206 | 0.7602 | 35.55 ms |
| 800 | `bm25` | 0.9524 | 0.9683 | 0.9683 | 0.8902 | 1.53 ms |
| 800 | `hybrid` | 0.9048 | 0.9206 | 0.9365 | 0.8279 | 46.10 ms |
| 800 | `hybrid_rerank` | 0.8730 | 0.9524 | 0.9841 | 0.8795 | 1567.07 ms |

### End-to-End Gemini Generation (`hybrid_rerank`, `chunk_size=500`, `top_k=5`, `n=70`, `gemini-3.5-flash-lite`)

- **Citation Accuracy (answerable, n=63)**: **92.06%** (58/63)
- **Average Grounding Faithfulness (answerable, n=63)**: **88.95%** (`0.8895`)
- **Unanswerable Refusal Accuracy (n=7)**: **100.00%** (7/7 exact refusals)
- **False Refusal Rate (answerable, n=63)**: **6.35%** (4/63)
- **Average Latency**: `1220.33 ms` retrieval + `2498.89 ms` generation = **`3742.65 ms` total**
- **Token Usage**: `212,555` total tokens across 70 queries (`3,036.5` avg tokens/query; cost marked unavailable as billing tier varies)

![Retrieval Recall & MRR Comparison](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/retrieval_recall_comparison.png)

![Chunk Size Sensitivity Comparison](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/chunk_size_comparison.png)

![Retrieval Latency Comparison](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/retrieval_latency_comparison.png)

---

## 17. Failure Analysis

12 genuine weak/failed cases are documented with root causes and measured before/after metrics in [docs/failure_analysis.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/failure_analysis.md). Key takeaways:
- Reducing `chunk_size` from `500` to `300` resolved `q25` (`RR 0.0 → 1.0`), `q54` (`RR 0.1429 → 1.0`), and `q38` (`RR 0.25 → 1.0`), lifting overall `hybrid_rerank` MRR from `0.8650` to `0.9405`.
- Cross-page sections (Paragraph 24 on Pages 33–34) lose section headers when strictly page-scoped (`q35` false refusal).
- Linear `pypdf` extraction flattened Annex IV table columns on Page 95 (`q62`), causing column misattribution.

---

## 18. Limitations

- `pypdf` linear text extraction does not preserve visual column boundaries in complex multi-column tables (Annex IV).
- In-memory BM25 index is rebuilt from SQLite chunks on startup—fast for hundreds of documents, not designed for web-scale multi-million-chunk corpora.
- Single-tenant optional Bearer token auth (`DOCINTEL_API_TOKEN`); no per-user RBAC.

---

## 19. Future Improvements

- Table-aware PDF parsing (`pdfplumber` / Markdown table reconstruction with repeated headers).
- Contextual chunk headers (prepending active chapter/section titles to each page-scoped chunk).
- Streaming responses via FastAPI SSE and Streamlit `st.write_stream`.
- Multi-query decomposition for comparative multi-page questions.

---

## Additional Documentation

- [docs/architecture.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/architecture.md)
- [docs/decisions.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/decisions.md)
- [docs/evaluation.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/evaluation.md)
- [docs/failure_analysis.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/failure_analysis.md)
- [docs/deployment.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/deployment.md)
- [docs/interview_notes.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/interview_notes.md)
