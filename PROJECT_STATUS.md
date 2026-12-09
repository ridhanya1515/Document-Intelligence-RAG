# Project Status — Document Intelligence RAG

Last Updated: 2026-12-09

## Completed Phases

1. **Phase 1 — Repository Inspection**: Preserved existing `config.py`, `clean.py`, `extract.py`, `scripts/`, RBI KYC PDF (107 pages, 230,622 chars), extracted JSONL, `.env`, and initial 9 tests.
2. **Phase 2 — Ingestion & Chunking**: Implemented upload validation, SHA-256 duplicate detection, malformed/encrypted PDF handling (`extract.py`), sentence-aware & heading-aware deterministic chunker (`chunk.py`, supporting 300/500/800 tokens), and `DocumentIngestionPipeline` (`pipeline.py`).
3. **Phase 3 — Embeddings & Vector Store**: Implemented lazy-loaded CPU `EmbeddingService` (`all-MiniLM-L6-v2`, 384-dim) and persistent `ChromaVectorStore` with metadata filtering, document deletion, and SQLite corruption pre-flight recovery.
4. **Phase 4 & 5 — 4-Mode Retrieval & Reranking**: Implemented `DenseRetriever`, `BM25Retriever` (with number normalization), `reciprocal_rank_fusion` (`RRF_K=60`), `HybridRetriever`, `CrossEncoderReranker` (`ms-marco-MiniLM-L-6-v2`), and unified `RetrievalEngine`.
5. **Phase 6 — Gemini Generation & Citations**: Implemented `GeminiClient` (`google-genai` SDK with retries, timeouts, token tracking, and 404 deprecated-model fallback to `gemini-3.5-flash-lite`), prompt-injection sanitization (`prompts.py`), citation validator (`citations.py`), exact refusal contract (`"I could not find this in the documents"`), and `RAGPipeline`.
6. **Phase 7 — Conversation Memory**: Implemented `SQLiteStore` (`documents`, `chunks`, `sessions`, `messages`) and `ConversationManager` with follow-up query rewriting.
7. **Phase 8 — FastAPI Backend**: Implemented all 9 required endpoints (`/health`, `/documents`, `/ask`, `/sessions`, etc.), Pydantic v2 schemas, secret-redacting logging, and optional Bearer token auth.
8. **Phase 9 — Streamlit Frontend**: Built `src/docintel/ui/streamlit_app.py` with document upload/deletion, 4-mode selector, session history, verified citations, expandable retrieved passages, and latency/token display.
9. **Phase 10 — Evaluation & Failure Analysis**: Created 70-question verified dataset (`eval/dataset/rbi_kyc_golden.jsonl`), executed 4×3 retrieval sweep + 70-question live Gemini E2E evaluation (`eval/results/`), generated 3 charts, and documented 12 real failure cases (`docs/failure_analysis.md`).
10. **Phase 11 — Automated Testing**: Expanded Pytest suite to **35 tests** (`35 passed`).
11. **Phase 12 — Docker, CI/CD & Deployment Prep**: Created `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.env.example`, `.github/workflows/ci.yml`, and `docs/deployment.md`.
12. **Phase 13 — Documentation & Interview Prep**: Completed `README.md`, `docs/architecture.md`, `docs/decisions.md`, `docs/evaluation.md`, `docs/failure_analysis.md`, `docs/interview_notes.md` (with 32 Q&As).

## Pending / Environment-Dependent Items

- **Docker Build & Run Test**: Docker CLI (`29.10.1`) and Compose (`v5.8.1`) are installed, but Docker Desktop engine daemon (`dockerDesktopLinuxEngine`) was not running during verification, so `docker compose build` / `up` was not executed.
- **Live Cloud Deployment**: Deployment guide prepared (`docs/deployment.md`), not deployed to a public host (requires user account/auth).
- **Live Streamlit Interactive Browser Session**: Code implemented and FastAPI backend verified; user can launch both locally using the commands in `README.md`.
