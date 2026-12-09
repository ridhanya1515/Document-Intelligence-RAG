# Evaluation Methodology & Measured Results

## 1. Golden Evaluation Dataset

- **Path**: [rbi_kyc_golden.jsonl](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/dataset/rbi_kyc_golden.jsonl)
- **Corpus**: `data/raw/rbi_kyc_master_direction_2016.pdf` (Reserve Bank of India Master Direction — Know Your Customer (KYC) Direction, 2016, updated as on August 14, 2025; **107 pages**, **230,622 extracted characters**).
- **Dataset Size**: **70 manually verified questions** (`63` answerable + `7` unanswerable = **10.0%** unanswerable).
- **Question Categories**:
  - `factual` (definitions, governance, prohibitions, procedures)
  - `multi_page` (answers spanning consecutive or multiple pages)
  - `multi_chunk` (answers combining clauses across separate chunks)
  - `numeric` (monetary thresholds like Rs. 50,000, Rs. 1 lakh, timelines like 2/8/10 years, 3 working days, 30 days)
  - `date` (issue dates, update dates, implementation deadlines)
  - `similar_terminology` (Customer vs Walk-in Customer, Cover vs Serial Payment, Company vs Partnership vs Unincorporated BO thresholds)
  - `table` (Annex IV FPI KYC matrix across Category I, II, and III)
  - `unanswerable` (7 out-of-corpus questions testing safe refusal)

Every answerable question was manually verified against the extracted page text in `data/processed/rbi_kyc_master_direction_2016.pages.jsonl` with ground-truth `expected_pages`, `expected_answer`, and `expected_evidence`.

---

## 2. Retrieval Sweep Results (4 Modes × 3 Chunk Sizes)

Executed via `eval/run_eval.py` across all **63 answerable questions** (`top_k=10` for Recall@3/5/10 and MRR; `chunk_overlap=50`, `RRF_K=60`, `rerank_pool_size=15`):

| Chunk Size | Chunks | Mode | Recall@3 | Recall@5 | Recall@10 | MRR | Avg Latency (ms) | P95 Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| 300 | 252 | `dense` | 0.9048 | 0.9365 | 0.9365 | 0.7937 | 29.78 | 36.84 |
| 300 | 252 | `bm25` | 0.9365 | 0.9524 | 0.9524 | 0.8690 | **2.13** | 3.49 |
| 300 | 252 | `hybrid` | 0.9524 | 0.9683 | **1.0000** | 0.8762 | 46.15 | 79.25 |
| 300 | 252 | `hybrid_rerank` | **0.9683** | **0.9841** | **1.0000** | **0.9405** | 1488.23 | 1806.69 |
| 500 | 154 | `dense` | 0.8413 | 0.8571 | 0.9206 | 0.7496 | 29.97 | 47.68 |
| 500 | 154 | `bm25` | 0.9206 | 0.9683 | 0.9683 | 0.8683 | **1.14** | 1.66 |
| 500 | 154 | `hybrid` | 0.8889 | 0.9048 | 0.9365 | 0.8286 | 25.81 | 30.56 |
| 500 | 154 | `hybrid_rerank` | 0.8730 | 0.9683 | 0.9841 | 0.8650 | 1554.70 | 1969.77 |
| 800 | 112 | `dense` | 0.8413 | 0.8571 | 0.9206 | 0.7602 | 35.55 | 62.62 |
| 800 | 112 | `bm25` | 0.9524 | 0.9683 | 0.9683 | 0.8902 | **1.53** | 2.24 |
| 800 | 112 | `hybrid` | 0.9048 | 0.9206 | 0.9365 | 0.8279 | 46.10 | 70.15 |
| 800 | 112 | `hybrid_rerank` | 0.8730 | 0.9524 | 0.9841 | 0.8795 | 1567.07 | 2081.65 |

### Key Retrieval Takeaways
1. **Best Overall Precision**: `chunk_size=300` with `hybrid_rerank` achieved **96.83% Recall@3**, **98.41% Recall@5**, **100.0% Recall@10**, and **0.9405 MRR**. Smaller chunks kept dense embeddings focused on single clauses rather than diluting multi-topic pages.
2. **BM25 Strength on Regulatory Text**: `bm25` alone achieved `0.8683–0.8902` MRR at **1–2 ms** latency because regulatory queries frequently contain exact terms (`CKYCR`, `V-CIP`, `NBFC`, `Section 51A`, `Rs. 50,000`).
3. **Why Hybrid + Rerank Beats Dense Alone**: Across all chunk sizes, `dense` alone suffered on numeric/exact terminology (`0.7496–0.7937` MRR), while `hybrid_rerank` recovered missed exact matches and lifted MRR by `+0.147` at `chunk=300` and `+0.115` at `chunk=500`.
4. **Latency Trade-off (CPU)**: On an Intel i3 CPU, `dense`/`bm25`/`hybrid` all run in `< 50 ms`, while `cross-encoder/ms-marco-MiniLM-L-6-v2` adds ~1.49–1.57 s per query over 15 candidates.

---

## 3. End-to-End RAG Evaluation (Live Gemini Generation)

Executed via `eval/run_eval.py --run-generation` on **all 70 questions** (`mode=hybrid_rerank`, `chunk_size=500`, `top_k=5`, active model `gemini-3.5-flash-lite` via automatic 404 fallback from deprecated `gemini-2.5-flash`):

| Metric | Measured Value | Notes |
|---|---|---|
| Questions Attempted / Completed | **70 / 70** (0 errors) | 63 answerable + 7 unanswerable |
| Citation Accuracy (Answerable, n=63) | **92.06%** (58 / 63) | Verified non-refusal with >=1 expected page & valid citation |
| Avg Faithfulness Score (Answerable, n=63) | **0.8895** (88.95%) | Deterministic lexical+numeric grounding in cited passages |
| Unanswerable Refusal Accuracy (n=7) | **100.00%** (7 / 7) | Exact match to `"I could not find this in the documents"` |
| False Refusal Rate (Answerable, n=63) | **6.35%** (4 / 63) | `q25`, `q35`, `q38`, `q54` |
| Overall Refusal Rate (n=70) | **15.71%** (11 / 70) | 7 true refusals + 4 false refusals |
| Avg Retrieval Latency | **1220.33 ms** | Includes dense + BM25 + RRF + CPU cross-encoder (`top_k=5`) |
| Avg Generation Latency | **2498.89 ms** | Live Gemini API latency including transient retries |
| Avg Total Query Latency | **3742.65 ms** | End-to-end `RAGPipeline.ask()` |
| Total Prompt Tokens | **205,987** | Measured from Gemini `usage_metadata` |
| Total Output Tokens | **6,568** | Measured from Gemini `usage_metadata` |
| Total Tokens (70 queries) | **212,555** | Avg **3,036.5 tokens / query** |
| Estimated API Cost (USD) | **Unavailable** | Pricing depends on free-tier vs paid Gemini API billing tier |

---

## 4. Saved Evaluation Artifacts

- [retrieval_comparison.csv](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/retrieval_comparison.csv) & [retrieval_comparison.json](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/retrieval_comparison.json)
- [e2e_evaluation.csv](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/e2e_evaluation.csv) & [e2e_evaluation.json](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/e2e_evaluation.json)
- [per_question_retrieval.json](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/per_question_retrieval.json) & [per_question_e2e.json](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/per_question_e2e.json)
- Charts:
  - [retrieval_recall_comparison.png](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/retrieval_recall_comparison.png)
  - [chunk_size_comparison.png](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/chunk_size_comparison.png)
  - [retrieval_latency_comparison.png](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/retrieval_latency_comparison.png)
