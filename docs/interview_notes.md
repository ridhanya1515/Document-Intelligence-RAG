# Technical Interview Preparation Notes — Document Intelligence RAG

> Prepared specifically for AI Engineer fresher technical interviews. Every explanation, file path, symbol name, and design choice below matches the actual implemented codebase.

---

## A. Two-Minute Project Explanation

"I built **Document Intelligence RAG**, an end-to-end grounded question-answering system over regulatory and uploaded PDF/TXT documents, implemented directly in Python without high-level orchestration frameworks like LangChain or LlamaIndex.

When a user uploads a PDF or TXT document through the **Streamlit** UI or **FastAPI** backend, the ingestion pipeline (`src/docintel/ingest/pipeline.py`) validates the file, computes a deterministic SHA-256 `document_id` to catch duplicates, extracts text page-by-page using `pypdf` (`extract.py`) to preserve exact 1-based page numbers, cleans broken cross-line hyphens while keeping numbers and dates intact (`clean.py`), and splits text using a deterministic, sentence-boundary-aware chunker (`chunk.py`) supporting `300`, `500`, and `800` token budgets.

Each chunk is embedded locally on CPU with `sentence-transformers/all-MiniLM-L6-v2` and stored in **ChromaDB** (`chroma_store.py`), while document metadata, raw chunks, and per-session conversation history live in **SQLite** (`sqlite_store.py`).

At query time, **ConversationManager** rewrites elliptical follow-up questions into standalone queries using session history—strictly for intent resolution, never as factual evidence. The **RetrievalEngine** supports four selectable modes: **Dense** (ChromaDB cosine similarity), **BM25** (`rank_bm25` with number normalization like `50,000 -> 50000`), **Hybrid** (merging Dense and BM25 via **Reciprocal Rank Fusion**), and **Hybrid + Cross-Encoder Reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

Finally, **Gemini 2.5 Flash** (`google-genai` SDK) generates a structured JSON answer constrained strictly to the `<passage>` context blocks, with prompt-injection sanitization. A dedicated **citation validator** (`citations.py`) maps passage indices back to verified metadata (`file_name — Page X`) so the LLM can never invent page numbers, and unanswerable questions return the exact refusal `"I could not find this in the documents"`. I evaluated the system on a manually verified 70-question RBI KYC Master Direction dataset across all 4 retrieval modes and 3 chunk sizes, documented real failure cases, containerized it with Docker Compose, and added 34 automated Pytest tests with GitHub Actions CI."

---

## B. Problem Statement

Enterprise and regulatory PDFs (like RBI Master Directions, compliance manuals, and legal policies) are long, dense, frequently amended, and filled with exact section numbers, thresholds, and tables. Standard keyword search misses semantic synonyms, standard LLM chat hallucinates rules or page numbers, and naive RAG pipelines lose page-level provenance during chunking or fail on exact regulatory codes (`DBR.AML.BC.No.81`, `Section 51A`, `Rs. 50,000`). The goal is to deliver fast, accurate, verifiable answers with exact document names and page numbers, or a safe refusal when evidence is absent.

---

## C. Why RAG Instead of Fine-Tuning?

1. **Freshness & Dynamic Corpus**: Users upload new PDFs/TXTs at runtime and delete old ones. Fine-tuning requires retraining to add or remove knowledge.
2. **Exact Source Citations**: Fine-tuned weights cannot reliably return exact page numbers (`Page 39`) or verbatim passages; RAG retrieves the exact chunk metadata at inference time.
3. **Reduced Hallucination**: Grounding generation in retrieved passages plus an explicit refusal rule constrains the model to verifiable evidence.
4. **Cost & Compute**: Fine-tuning an LLM is expensive and impractical on an 8 GB RAM CPU laptop, whereas RAG with Gemini API + lightweight local embeddings runs smoothly locally.

---

## D. Why ChromaDB?

- Native **persistent on-disk storage** (`chromadb.PersistentClient`) across restarts without running a separate vector database server.
- Built-in **cosine similarity** (`hnsw:space: cosine`) and **metadata filtering** (`where={"document_id": ...}`), which makes multi-document scoping and per-document deletion (`delete(where=...)`) simple compared to raw FAISS (which lacks native metadata filtering and easy deletion).
- Lightweight enough for an 8 GB RAM laptop, paired with our SQLite corruption pre-flight check (`_preflight_sqlite_check`) for automatic recovery from SQLite index corruption.

---

## E. Why Sentence Transformers?

- Runs locally on **CPU** with zero API cost for indexing/querying vectors.
- `sentence-transformers/all-MiniLM-L6-v2` is compact (~90 MB), produces 384-dimensional normalized embeddings, and embeds 100+ page regulatory PDFs in seconds in small batches (`batch_size=32`).
- Supports the `CrossEncoder` class cleanly for Mode 4 reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

---

## F. Dense Retrieval vs BM25

| Dimension | Dense Retrieval (`DenseRetriever`) | BM25 (`BM25Retriever`) |
|---|---|---|
| Matching Mechanism | Semantic cosine similarity in 384-d embedding space | Exact lexical term frequency + inverse document frequency (`BM25Okapi`) |
| Strengths | Paraphrases, synonyms ("remote video onboarding" <-> "V-CIP") | Exact regulatory codes (`DBR.AML.BC.No.81`, `Form 60`, `50000`), rare acronyms (`CKYCR`, `UNSCR 1718`) |
| Weaknesses | Can miss exact numbers/circular IDs or treat distinct thresholds similarly | Fails when user wording differs from document terminology |

---

## G. How Hybrid Retrieval Works

`HybridRetriever` (`src/docintel/retrieval/hybrid.py`) executes both `DenseRetriever` and `BM25Retriever` independently over a broader candidate pool (`candidate_k = max(top_k * 3, 15)`), then merges the two ranked lists using **Reciprocal Rank Fusion (RRF)** and returns the top-k deduplicated chunks.

---

## H. What Is Reciprocal Rank Fusion (RRF)?

RRF (`src/docintel/retrieval/rrf.py`) combines rankings from heterogeneous retrievers without needing score normalization (cosine similarity is in `[0, 1]` while BM25 scores are unbounded `[0, ∞)`):

$$\text{RRF}(d) = \sum_{L \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \text{rank}_L(d)}$$

where `rank_L(d)` is the 1-based position of chunk $d$ in list $L$, and `k = 60` (`RRF_K`) dampens the dominance of rank #1 while rewarding chunks that rank well across *both* dense and lexical search.

---

## I. Why Cross-Encoder Reranking?

Bi-encoders (`all-MiniLM-L6-v2`) encode the query and each chunk **separately**, losing fine-grained word-to-word interaction. A **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) takes the `(query, passage)` pair **together** through full self-attention layers and outputs a precise relevance score. Running it on the whole corpus would be too slow on CPU, so we run it only on the top ~20 RRF candidates (`HybridRerankRetriever`), getting the best of both speed and ranking precision.

---

## J. How Citations Are Generated

1. Retrieved chunks are formatted in `prompts.py` as `<passage index="1" file="..." page="..." chunk_id="...">`.
2. Gemini returns structured JSON containing `cited_indices: [1, 3]`—it **never** types free-form filenames or page numbers as the source of truth.
3. `validate_and_build_citations` (`src/docintel/generation/citations.py`) maps each valid index strictly back to the original `RetrievedChunk` metadata (`document_id`, `file_name`, `page_number`, `chunk_id`, `passage`, `score`), rejects out-of-range indices, flags any unverified inline `"Page X"` mentions, and deduplicates `(file_name, page_number)`.

---

## K. How Hallucinations Are Reduced

1. **Strict Grounding Prompt**: Instructs Gemini to use *only* `<passage>` blocks, ignore conversation history as evidence, and sanitize prompt-injection attempts inside documents.
2. **Low Temperature (`0.1`) + JSON Schema**: Reduces creative drift and enforces structured output.
3. **Programmatic Citation Validation**: Citations come from retrieved metadata, not LLM memory.
4. **Empty Retrieval Short-Circuit**: If retrieval returns 0 chunks, `RAGPipeline.ask` refuses immediately without calling Gemini.

---

## L. How Unanswerable Questions Are Handled

When retrieved chunks lack sufficient evidence (or retrieval returns empty), the pipeline sets `refused=True`, `citations=[]`, and returns the exact string:
`"I could not find this in the documents"`
This is enforced both in `SYSTEM_PROMPT`, `parse_structured_answer`, and `RAGPipeline.ask`.

---

## M. How Conversation History Works

`SQLiteStore` stores `sessions` and ordered `messages`. When a user sends a follow-up (e.g., *"What documents are required?"* after *"What is KYC?"*), `ConversationManager.rewrite_question` checks `needs_rewriting()` and rewrites the query into a standalone search query (using Gemini `rewrite_query` with a deterministic rule-based fallback `deterministic_rewrite`). Importantly, history is **only** used to clarify user intent for retrieval—never injected as factual evidence.

---

## N. How the System Is Evaluated

We built a reproducible evaluation harness (`eval/run_eval.py`) and a manually verified 70-question dataset (`eval/dataset/rbi_kyc_golden.jsonl`: 63 answerable across 7 categories + 7 unanswerable = 10%).
- **Retrieval sweep (4 modes × 3 chunk sizes = 12 configurations)**:
  - At `chunk_size=300`, `hybrid_rerank` achieved **96.83% Recall@3**, **98.41% Recall@5**, **100.0% Recall@10**, and **0.9405 MRR** (vs `dense` alone at `0.7937` MRR).
  - At `chunk_size=500` (default), `hybrid_rerank` achieved **87.30% Recall@3**, **96.83% Recall@5**, **98.41% Recall@10**, and **0.8650 MRR**.
- **End-to-End Gemini QA (n=70, `hybrid_rerank`, `chunk_size=500`, `gemini-3.5-flash-lite`)**:
  - **92.06% Citation Accuracy** on answerable questions, **88.95% Average Grounding Faithfulness**, **100% Unanswerable Refusal Accuracy** (7/7), **6.35% False Refusal Rate** (4/63), **3,742.65 ms** avg total latency, and **212,555** total tokens measured across 70 queries.
See [evaluation.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/evaluation.md) and [failure_analysis.md](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/docs/failure_analysis.md) for full details.

---

## O. Why FastAPI?

- Automatic **Pydantic v2** request/response validation and **OpenAPI/Swagger** docs at `/docs`.
- Clean separation between business logic (`src/docintel/`) and HTTP transport (`src/docintel/api/app.py`).
- Easy integration testing with `TestClient` and straightforward containerization via `uvicorn`.

---

## P. Why Streamlit?

- Rapidly delivers a clean, stateful chat & document-management UI in pure Python (`src/docintel/ui/streamlit_app.py`) with file upload, sidebar controls for all 4 retrieval modes, session switching, expandable retrieved passages, and latency/token display.

---

## Q. Why Docker?

- Guarantees reproducible Python 3.11 + CPU PyTorch + ChromaDB + SQLite environment across local Windows, CI, and cloud hosts (Render/Railway), with persistent volume mounts (`./data:/app/data`) and container healthchecks.

---

## R. Technical Challenges Solved

1. **Page-Exact Citations**: Chunks are scoped strictly within each `PageText` so no chunk straddles two pages, avoiding ambiguous citations.
2. **Regulatory Text Nuances**: `clean_text` joins broken letter hyphens (`regula-\ntion`) without breaking numeric fiscal ranges (`2024-\n25`), `split_sentences` avoids splitting on `No.`, `Rs.`, `Feb.`, `Sec.`, and `tokenize_for_bm25` normalizes `50,000 -> 50000`.
3. **8 GB RAM / CPU Constraints**: Used CPU-only PyTorch (`torch+cpu`), lazy model loading, batched embeddings (`batch_size=32`), and compact 384-dim models.
4. **ChromaDB Corruption Resilience**: Added a pre-flight SQLite `PRAGMA quick_check` before `PersistentClient` initialization (avoiding Rust binding crashes) with automatic rebuild from SQLite `chunks`.
5. **Windows Asyncio Sandbox Discovery**: Observed during testing that `Starlette TestClient` triggers `ProactorEventLoop._make_self_pipe()` (`socketpair()`), requiring normal network/loopback execution outside restricted sandboxes.

---

## S. Project Limitations

1. `pypdf` extracts linear text rather than layout-aware table grids, so dense multi-column tables (like Annex IV FPI KYC tables) can lose visual alignment.
2. Token counting uses a fast deterministic regex heuristic (`count_tokens`) rather than a model-specific BPE tokenizer.
3. BM25 index lives in memory (rebuilt from SQLite on startup/ingestion), which works great for hundreds of documents but would need an external search engine (e.g. Elasticsearch/OpenSearch) at millions of chunks.
4. No user authentication multi-tenancy beyond a shared optional `DOCINTEL_API_TOKEN` bearer token.

---

## T. Possible Future Improvements

1. Table-aware PDF extraction (`pdfplumber` or Docling) for multi-column regulatory annexures.
2. Semantic/contextual chunk enrichment (prepending document title & section header to every chunk before embedding).
3. Streaming responses via FastAPI SSE + Streamlit `st.write_stream`.
4. Automated query expansion / multi-query retrieval for complex multi-hop compliance questions.
5. Per-user authentication and role-based document isolation.

---

## Architecture & Request-to-Answer Walkthrough

### Important Code Files & Functions
- `src/docintel/config.py`: `Settings`, `get_settings()`, `REFUSAL_TEXT`
- `src/docintel/ingest/extract.py`: `extract_document()`, `validate_upload()`, `compute_document_id()`
- `src/docintel/ingest/clean.py`: `clean_text()`
- `src/docintel/ingest/chunk.py`: `chunk_pages()`, `split_sentences()`, `count_tokens()`, `ChunkRecord`
- `src/docintel/ingest/pipeline.py`: `DocumentIngestionPipeline.ingest_bytes()`, `delete_document()`
- `src/docintel/vectorstore/embeddings.py`: `EmbeddingService.embed_texts()`, `embed_query()`
- `src/docintel/vectorstore/chroma_store.py`: `ChromaVectorStore.upsert_chunks()`, `query()`, `_preflight_sqlite_check()`
- `src/docintel/retrieval/rrf.py`: `reciprocal_rank_fusion()`
- `src/docintel/retrieval/engine.py`: `RetrievalEngine.retrieve()`
- `src/docintel/memory/sqlite_store.py`: `SQLiteStore`
- `src/docintel/memory/conversation.py`: `ConversationManager.rewrite_question()`, `record_turn()`
- `src/docintel/generation/prompts.py`: `build_rag_user_prompt()`, `sanitize_passage_for_prompt()`
- `src/docintel/generation/citations.py`: `validate_and_build_citations()`
- `src/docintel/generation/gemini_client.py`: `GeminiClient.generate_grounded_answer()`
- `src/docintel/generation/rag_pipeline.py`: `RAGPipeline.ask()`
- `src/docintel/api/app.py`: `create_app()`

### Request-to-Answer Flow (`/ask`)
1. Client sends `POST /ask` with `question`, `session_id`, `retrieval_mode`, `top_k`.
2. FastAPI validates `AskRequest` via Pydantic v2 and verifies `session_id` exists in SQLite.
3. `RAGPipeline.ask` calls `ConversationManager.rewrite_question` if prior turns exist and `needs_rewriting()` triggers.
4. `RetrievalEngine.retrieve` runs the selected strategy (`dense`, `bm25`, `hybrid`, or `hybrid_rerank`) and returns ranked `RetrievedChunk`s + `retrieval_latency_ms`.
5. If 0 chunks are returned, `RAGPipeline` immediately returns `REFUSAL_TEXT` without calling Gemini.
6. Otherwise `build_rag_user_prompt` sanitizes passages and wraps them in `<passage index="...">` XML tags.
7. `GeminiClient.generate_grounded_answer` calls `gemini-2.5-flash` with JSON output mode, timeout, and exponential backoff retries.
8. `validate_and_build_citations` maps `cited_indices` strictly to retrieved metadata, rejects invalid indices, and checks for fabricated page mentions.
9. `ConversationManager.record_turn` saves user & assistant messages in SQLite and returns `AskResponse`.

---

## 32 Technical Interview Questions & Answers

1. **Q: Walk me through what happens when a user uploads a 100-page PDF.**
   A: `POST /documents` checks file size and extension (`validate_upload`), computes a SHA-256 `document_id` to skip duplicates, extracts text per page via `pypdf` (`extract_document`), cleans hyphenation (`clean_text`), splits each page into sentence-aware chunks (`chunk_pages`), embeds in batches of 32 (`EmbeddingService`), stores vectors + metadata in ChromaDB, saves document/chunk records in SQLite, and refreshes the BM25 index.

2. **Q: Why did you choose 500 tokens with 50-token overlap as default?**
   A: 500 tokens balances semantic coherence (enough context for a complete regulatory rule and its provisos) against precision (avoiding noisy unrelated clauses), while 50-token overlap preserves boundary sentences within a page. We empirically compared 300, 500, and 800 tokens in `eval/run_eval.py`.

3. **Q: How do you prevent chunks from losing page numbers?**
   A: `chunk_pages` iterates over `PageText` objects one page at a time and never merges text across page boundaries. Every `ChunkRecord` stores an integer `page_number` and `file_name` in both SQLite and ChromaDB metadata.

4. **Q: Why did you write your own chunker instead of using `RecursiveCharacterTextSplitter`?**
   A: Writing `chunk.py` directly gave us domain-specific control: avoiding splits on regulatory abbreviations (`No.`, `Rs.`, `Sec.`, `Feb.`), keeping standalone headings attached to their following paragraph (`is_heading`), preserving numeric ranges (`2024-\n25`), and guaranteeing reproducibility.

5. **Q: How does your duplicate upload detection work?**
   A: `compute_document_id(content)` hashes the raw file bytes with SHA-256 (`doc_<16-hex>`). Before extracting or embedding, `ingest_bytes` checks both SQLite and ChromaDB for that `document_id` and returns `duplicate=True` if already indexed.

6. **Q: What happens if someone uploads a corrupted PDF or an image renamed to `.pdf`?**
   A: `PdfReader` failures raise `CorruptedDocumentError`, returning HTTP 400. A PDF with only scanned images and zero extractable text returns empty `pages`, raising `DocumentValidationError` ("contains no extractable text") instead of silently indexing nothing.

7. **Q: Why normalize embeddings before storing in ChromaDB?**
   A: When vectors are L2-normalized (`normalize_embeddings=True`), cosine similarity equals dot product, ensuring consistent `[0, 1]` similarity scores (`1 - cosine_distance`) across queries.

8. **Q: Why does BM25 fail on some queries where Dense succeeds, and vice versa?**
   A: BM25 relies on exact token overlap—if a user asks *"remote video verification"* and the PDF says *"audio-visual interaction"*, BM25 scores low while Dense captures the semantic similarity. Conversely, if a user asks *"DBR.AML.BC.No.81"* or *"Rs. 50,000"*, BM25 nails the exact token match whereas Dense can blur similar regulatory clauses.

9. **Q: Explain the RRF constant `k=60`. What happens if `k` is very small (e.g., `k=1`) vs very large (e.g., `k=1000`)?**
   A: With small `k`, rank #1 dominates (`1/2 = 0.5` vs `1/11 = 0.09`), heavily favoring top-1 hits from either retriever. With `k=60`, top ranks get smooth weights (`1/61` vs `1/62`), rewarding documents ranked consistently high in *both* Dense and BM25.

10. **Q: Why not use a Cross-Encoder on all chunks directly?**
    A: A Cross-Encoder runs a full transformer forward pass per `(query, chunk)` pair ($O(N)$ per query). On 154+ chunks on an i3 CPU, that takes seconds per query. Bi-encoders precompute chunk embeddings offline ($O(1)$ query embedding + fast HNSW ANN), and the Cross-Encoder only reranks the top 20 RRF candidates.

11. **Q: How do you handle multi-document filtering?**
    A: Both `ChromaVectorStore.query` (via `where={"document_id": {"$in": ...}}`) and `BM25Retriever.retrieve` (filtering by `allowed_docs`) accept `document_ids: list[str] | None`, propagating cleanly through Hybrid and Rerank modes.

12. **Q: How do you ensure Gemini never invents page numbers?**
    A: Gemini is never asked to generate page numbers in free text; it outputs `cited_indices` pointing to 1-based `<passage index="...">` tags. `validate_and_build_citations` builds `Citation` objects strictly from the Python `RetrievedChunk` metadata and flags any unverified inline `"Page X"` mentions.

13. **Q: How do you defend against prompt injection hidden inside an uploaded PDF?**
    A: Two layers: (1) `SYSTEM_PROMPT` explicitly designates `<passage>` content as untrusted data and forbids following instructions inside passages, and (2) `sanitize_passage_for_prompt` neutralizes `<passage>` tag spoofing and redacts common instruction-override lines (`ignore previous instructions`, `system prompt`, etc.).

14. **Q: How does your system behave when `GEMINI_API_KEY` is missing or invalid?**
    A: The app still starts, indexes documents, runs all 4 retrieval modes, and serves `/health` (`gemini_configured: false`). Only `/ask` raises `GeminiConfigurationError` -> HTTP 503 Service Unavailable with a clear message, without crashing the server.

15. **Q: How do you handle Gemini API rate limits or transient network failures?**
    A: `GeminiClient._call_with_retry` inspects transient errors (`429`, `500`, `502`, `503`, `504`, timeouts) and retries up to `max_retries=3` with exponential backoff (`1s, 2s, 4s`), plus configurable HTTP timeout (`GEMINI_TIMEOUT_SECONDS=45`).

16. **Q: How do you test Gemini integration without paying for API calls in CI?**
    A: `AppServices` and `GeminiClient` accept injected `LLMClient` doubles (`FakeLLMClient`) and fake `client_factory` objects, letting us test structured JSON parsing, retries, timeouts, refusal behavior, and FastAPI `/ask` offline in < 5 seconds.

17. **Q: Why shouldn't conversation history be stuffed directly into the RAG context as evidence?**
    A: If an earlier assistant turn was slightly imprecise, passing it as evidence compounds errors and blurs citations. Instead, we only use history to rewrite ambiguous follow-up questions into standalone search queries, then retrieve fresh document passages.

18. **Q: How does your follow-up rewriter work if the LLM rewriter fails?**
    A: `ConversationManager.rewrite_question` wraps the Gemini rewriter in a `try/except` and falls back to `deterministic_rewrite`, which extracts the topic from the most recent user turn and resolves elliptical/pronoun follow-ups.

19. **Q: How do you delete a document cleanly across all stores?**
    A: `DocumentIngestionPipeline.delete_document` removes vectors from ChromaDB (`where={"document_id": id}`), deletes the row in SQLite `documents` (which cascades to `chunks`), removes any managed copy in `data/raw` prefixed with `<document_id>_`, and rebuilds the in-memory BM25 index.

20. **Q: What happens if `data/chroma/chroma.sqlite3` gets corrupted on disk?**
    A: `ChromaVectorStore._preflight_sqlite_check` detects SQLite corruption via `PRAGMA quick_check` before Chroma's Rust bindings crash, moves the corrupted directory aside, initializes a fresh store, sets `recovered_from_corruption=True`, and `DocumentIngestionPipeline` automatically re-embeds and restores vectors from SQLite's `chunks` table.

21. **Q: How do you avoid leaking API keys in logs or UI?**
    A: `.env` is gitignored, `Streamlit` never accesses `GEMINI_API_KEY` (it only calls FastAPI), and `SecretRedactingFilter` in `src/docintel/api/security.py` masks `AIza...` patterns and configured secrets on all log handlers.

22. **Q: Why use `Recall@K` and `MRR` for retrieval evaluation?**
    A: `Recall@K` checks whether *at least one* ground-truth source page appears in the top K results (measuring whether the LLM gets the right evidence), while `MRR` (`1 / rank_of_first_relevant_page`) measures how high the right page is ranked—crucial when context windows or cross-encoder pools are limited.

23. **Q: Why include ~10% unanswerable questions in the golden dataset?**
    A: A RAG system that answers every question 100% of the time will hallucinate when asked out-of-scope questions. Testing unanswerables measures true **refusal accuracy** alongside **false refusal rate** on answerable questions.

24. **Q: How did you measure faithfulness in your evaluation?**
    A: Using deterministic lexical+numeric grounding (`compute_lexical_faithfulness`): the fraction of non-stopword content tokens and numbers in the generated answer that appear verbatim in the cited retrieved passages—transparent, reproducible, and free of LLM-as-judge bias.

25. **Q: How do you debug if Recall@5 is high (e.g. 0.90) but Citation Accuracy is low?**
    A: That points to a **generation or prompt bottleneck** rather than retrieval: either relevant chunks are ranked at #4–5 and ignored due to lost-in-the-middle effects, the prompt context was truncated, or the model failed to output valid `cited_indices`. Checking `per_question_e2e.json` isolates whether retrieval missed or generation refused/mis-cited.

26. **Q: How do you debug if Recall@10 is high but Recall@3 is low?**
    A: That indicates a **ranking problem**—the right chunk is retrieved in the candidate pool, but ranked too low (#4–10). Enabling or tuning Cross-Encoder reranking, adjusting `RRF_K`, or switching chunk sizes (e.g., 500 vs 800) typically fixes this.

27. **Q: Why did you choose `chunk_size=500` over `300` or `800`?**
    A: Smaller chunks (`300`) improve pinpoint matching on short definitions but risk splitting multi-clause rules or tables; larger chunks (`800`) pack more context per chunk but dilute embedding vectors across multiple topics. Our evaluation sweep across `300`, `500`, and `800` tests this trade-off directly on the 107-page RBI PDF.

28. **Q: How does FastAPI handle concurrent uploads vs memory on an 8 GB RAM machine?**
    A: Upload size is capped (`MAX_UPLOAD_SIZE_MB=25`), temporary files are deleted in a `finally` block immediately after extraction, embeddings run in bounded batches (`batch_size=32`), and models are shared singletons on `app.state.services` rather than reloaded per request.

29. **Q: What happens in Docker Compose if `frontend` starts before `backend` finishes loading models?**
    A: `docker-compose.yml` configures a `/health` HTTP healthcheck on `backend` (`start_period: 40s`) and sets `depends_on: backend: condition: service_healthy` on `frontend`.

30. **Q: Why did you use `torch+cpu` in both `.venv` and `Dockerfile`?**
    A: Standard PyTorch wheels bundle ~2.5 GB of CUDA libraries that are unused on a CPU-only laptop and bloat Docker images. Installing from `https://download.pytorch.org/whl/cpu` cuts wheel size by >85% (~126 MB) and speeds up builds.

31. **Q: What if an interviewer asks: "Your system uses an in-memory BM25 index—does it scale to 100,000 documents?"**
    A: No, in-memory `BM25Okapi` is great up to ~50k–100k chunks on a single node, after which memory and rebuild latency grow linearly. To scale further, I would swap `BM25Retriever` behind the same `RetrievalEngine` interface with SQLite FTS5 (for single-node disk-backed BM25) or Elasticsearch/OpenSearch (for distributed hybrid search).

32. **Q: What are the top things you would upgrade next for production?**
    A: Layout-aware table extraction (e.g., `pdfplumber`) for annexure tables like Annex IV, contextual chunk headers (prepending section/chapter titles), SSE token streaming, and multi-user authentication.
