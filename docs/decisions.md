# Engineering & Architectural Decisions

This document captures the key technical trade-offs made for Document Intelligence RAG, tailored for an 8 GB RAM / Intel i3 CPU laptop while maintaining production-grade RAG engineering practices.

## 1. Direct Implementation Over LangChain / LlamaIndex
- **Decision**: Implemented ingestion, chunking, BM25, RRF, cross-encoder reranking, prompt formatting, citation validation, and Gemini integration directly in modular Python.
- **Why**: Full transparency and control over citation metadata propagation, deterministic chunking boundaries, RRF math, and failure debugging without framework abstraction overhead.

## 2. ChromaDB Over FAISS
- **Decision**: Used persistent `ChromaDB` (`PersistentClient`) with cosine distance.
- **Why**: ChromaDB natively supports persistent on-disk storage alongside rich per-chunk metadata filtering (`document_id`, `file_name`, `page_number`) and document deletion (`where={"document_id": ...}`), whereas raw FAISS indices lack built-in metadata filtering and per-document deletion without an external mapping layer.
- **Resilience**: Added a pre-flight `sqlite3` `PRAGMA quick_check` in `ChromaVectorStore` so corrupted vector files are backed up and automatically rebuilt from SQLite's `chunks` table.

## 3. Lightweight CPU Models (`all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`)
- **Decision**: Selected `sentence-transformers/all-MiniLM-L6-v2` (384-dim, ~90 MB) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB), paired with CPU-only PyTorch (`torch+cpu`).
- **Why**: Fits comfortably inside 8 GB RAM alongside FastAPI, Streamlit, and ChromaDB, avoids a 2.5+ GB CUDA PyTorch install, and delivers sub-second retrieval on 100+ page regulatory PDFs. Both models are lazy-loaded on first use.

## 4. Hybrid Retrieval (Dense + BM25) + Reciprocal Rank Fusion + Cross-Encoder Reranking
- **Decision**: Implemented four selectable retrieval modes (`dense`, `bm25`, `hybrid`, `hybrid_rerank`) with `RRF_K = 60` and rerank candidate pool size `20`.
- **Why**: Regulatory documents contain exact alphanumeric identifiers (`DBR.AML.BC.No.81/14.01.001/2015-16`, `Section 51A`, `Form 60`, `Rs. 50,000`) where BM25 excels, alongside conceptual queries (`politically exposed persons`, `customer due diligence`) where dense semantic vectors excel. RRF fuses rankings without needing score calibration across cosine similarity and unbounded BM25 scores, and the cross-encoder jointly attends across `(query, passage)` tokens to refine the top-k order.

## 5. Page-Scoped Deterministic Chunking
- **Decision**: Chunk strictly within each `PageText` rather than across page boundaries, using sentence-boundary-aware splitting and heading attachment (`300`, `500`, `800` token budgets).
- **Why**: Cross-page chunks create ambiguous page citations (`Page 12 or 13?`). Scoping chunks per page guarantees every `ChunkRecord` maps to an exact 1-based `page_number`. A deterministic regex token counter avoids external tokenizer downloads and makes chunking 100% reproducible.

## 6. SQLite as Metadata, Chunk, and Session Store
- **Decision**: Store document metadata, full chunk texts (for instant BM25 rebuild on restart), and per-session conversation history in SQLite (`data/docintel.db`).
- **Why**: Zero external database server required, ACID transactions, foreign-key cascading deletes for documents and sessions, and instantaneous BM25 index hydration on API startup.

## 7. Anti-Hallucination & Citation Validation Architecture
- **Decision**: Force Gemini to return structured JSON (`is_answerable`, `answer`, `cited_indices`) referencing `<passage index="...">` tags, and construct citations exclusively from retrieved chunk metadata in `validate_and_build_citations`.
- **Why**: LLMs frequently misremember page numbers when asked to type citations free-form. By referencing 1-based passage indices and validating them programmatically against `retrieved_chunks`, fabricated indices and unverified page references are rejected, and unanswerable queries return the exact contract string `"I could not find this in the documents"`.

## 8. Follow-up Query Rewriting vs History Injection
- **Decision**: Use conversation history strictly to rewrite elliptical follow-ups into standalone retrieval queries (`ConversationManager.rewrite_question`), never passing prior assistant answers as factual evidence to the RAG prompt.
- **Why**: Prevents conversational hallucination drift (an earlier error compounding into later turns) and ensures every answer remains grounded in retrieved document passages.
