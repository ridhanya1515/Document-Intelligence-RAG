# System Architecture

## Overview

Document Intelligence RAG is a modular, framework-free (no LangChain / no LlamaIndex) Retrieval-Augmented Generation system built for regulatory and technical document question answering with strict page-level citations and explicit hallucination/refusal controls.

```mermaid
flowchart TB
    User["User (Streamlit UI / REST Client)"]
    UI["Streamlit Frontend<br/>src/docintel/ui/streamlit_app.py"]
    API["FastAPI Backend<br/>src/docintel/api/app.py"]
    Ingest["Ingestion Pipeline<br/>src/docintel/ingest/pipeline.py"]
    Extract["PDF/TXT Extractor<br/>extract.py & clean.py"]
    Chunk["Sentence-Aware Chunker<br/>chunk.py (300/500/800 tok)"]
    Embed["SentenceTransformer Embedder<br/>all-MiniLM-L6-v2 (CPU)"]
    Chroma[("ChromaDB<br/>Persistent Vector Store")]
    SQLite[("SQLite<br/>Metadata, Chunks & Sessions")]
    Mem["Conversation Manager<br/>Follow-up Query Rewriter"]
    Ret["4-Mode Retrieval Engine<br/>Dense | BM25 | Hybrid RRF | Hybrid+Rerank"]
    Rerank["Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2"]
    Prompt["Prompt Builder & Injection Filter<br/>prompts.py"]
    Gemini["Google Gemini API<br/>google-genai SDK"]
    Cite["Citation Validator<br/>citations.py"]

    User <--> UI
    UI <--> API
    API --> Ingest
    Ingest --> Extract --> Chunk
    Chunk --> Embed --> Chroma
    Chunk --> SQLite
    API --> Mem <--> SQLite
    Mem --> Ret
    Ret <--> Chroma
    Ret <--> SQLite
    Ret --> Rerank
    Ret --> Prompt --> Gemini --> Cite --> API
```

## Component Breakdown

### 1. Document Ingestion & Text Cleaning (`src/docintel/ingest/`)
- **`extract.py`**: Validates extensions (`.pdf`, `.txt`, `.text`), size limits (`MAX_UPLOAD_SIZE_MB=25`), empty files, binary payloads disguised as text, password-protected PDFs, and malformed PDFs (`CorruptedDocumentError`). Generates deterministic SHA-256 `document_id`s (`doc_<16-hex>`) for duplicate detection. Extracts 1-based page numbers via `pypdf`.
- **`clean.py`**: Joins cross-line alphabetic hyphenations (`regula-\ntion` -> `regulation`) while preserving numeric ranges (`2024-\n25`), strips null bytes, collapses extra whitespace, and keeps paragraph breaks.
- **`chunk.py`**: Deterministic regex token counter (`count_tokens`) + heading-aware, sentence-boundary-preserving chunker supporting `300`, `500`, and `800` token budgets with configurable overlap (`50` tokens). Each `ChunkRecord` retains `chunk_id`, `document_id`, `file_name`, `file_type`, `page_number`, `chunk_index`, `token_count`, and `upload_timestamp`.
- **`pipeline.py`**: `DocumentIngestionPipeline` coordinates validation, temporary file cleanup, extraction, chunking, embedding, ChromaDB upsert, SQLite persistence, BM25 index refresh, and document deletion across all stores.

### 2. Vector Storage & Embeddings (`src/docintel/vectorstore/`)
- **`embeddings.py`**: Lazy-loading `EmbeddingService` using `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, CPU-only, normalized embeddings, batch size 32).
- **`chroma_store.py`**: `ChromaVectorStore` wrapping `chromadb.PersistentClient` with cosine similarity (`hnsw:space=cosine`), metadata filtering by `document_id`, duplicate checks, document deletion, and pre-flight SQLite corruption detection + automatic recovery from SQLite `chunks` table.

### 3. Four-Mode Retrieval Engine (`src/docintel/retrieval/`)
- **`dense.py`**: Cosine similarity search over ChromaDB embeddings.
- **`bm25.py`**: `BM25Okapi` (`rank_bm25`) with regulatory-aware tokenization (normalizes comma-formatted numbers like `50,000` -> `50000` and splits alphanumeric circular codes).
- **`rrf.py`**: Reciprocal Rank Fusion: $\text{score}(d) = \sum_{L} \frac{1}{k + \text{rank}_L(d)}$ with configurable `RRF_K = 60`.
- **`hybrid.py`**: Merges Dense and BM25 candidate pools via RRF.
- **`rerank.py`**: Cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scoring `(query, passage)` pairs over the top RRF candidate pool (`pool_size=20`).
- **`engine.py`**: Unified `RetrievalEngine` dispatching `"dense"`, `"bm25"`, `"hybrid"`, and `"hybrid_rerank"`, tracking retrieval latency and candidate counts.

### 4. Conversation Memory (`src/docintel/memory/`)
- **`sqlite_store.py`**: Normalized SQLite schema (`documents`, `chunks`, `sessions`, `messages`) with foreign-key cascading deletes and transactional error handling.
- **`conversation.py`**: `ConversationManager` stores ordered turns per session, auto-titles new sessions, and rewrites context-dependent follow-up queries into standalone search queries (via Gemini with deterministic fallback) without ever using chat history as factual evidence.

### 5. Grounded Generation & Citations (`src/docintel/generation/`)
- **`prompts.py`**: Wraps retrieved passages in `<passage index="..." file="..." page="...">` XML blocks, neutralizes prompt-injection directives, and requires JSON output with `is_answerable`, `answer`, and `cited_indices`.
- **`gemini_client.py`**: Official `google-genai` SDK client with API timeout handling, exponential backoff retries on transient HTTP/rate-limit errors (`429`, `500`, `502`, `503`, `504`), token usage extraction, and secret-safe error reporting.
- **`citations.py`**: `validate_and_build_citations` ensures every citation maps strictly to an actual retrieved chunk, rejects out-of-range indices, detects fabricated inline page mentions, and deduplicates `(file_name, page_number)` pairs.
- **`rag_pipeline.py`**: Orchestrates follow-up rewriting -> retrieval -> refusal short-circuit -> Gemini generation -> citation validation -> SQLite turn persistence.

### 6. Backend & Frontend (`src/docintel/api/`, `src/docintel/ui/`)
- **`api/app.py`**: FastAPI service exposing `/health`, `/documents`, `/ask`, and `/sessions` endpoints with Pydantic v2 validation, OpenAPI Swagger docs, secret-redacting log filter (`api/security.py`), and optional Bearer token protection (`DOCINTEL_API_TOKEN`).
- **`ui/streamlit_app.py`**: Interactive UI with sidebar document upload/deletion, 4-mode retrieval selector, session switcher, chat interface, formatted page citations, expandable retrieved passages with per-stage scores, and latency/token telemetry.
