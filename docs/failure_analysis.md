# RAG Failure Analysis

This document records **12 genuine failed or weak examples** observed directly in our measured evaluation outputs ([per_question_e2e.json](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/per_question_e2e.json) and [per_question_retrieval.json](file:///C:/Users/abish/Downloads/Document%20Intelligence%20RAG/eval/results/per_question_retrieval.json)) over the 107-page RBI KYC Master Direction.

---

## Summary of Observed Failure Modes

- **5 E2E Failures** (`4` false refusals: `q25`, `q35`, `q38`, `q54`; `1` multi-location citation mismatch: `q14`).
- **2 E2E Partial/Weak Answers** (`q07` missed one of two sub-questions; `q62` table column misalignment).
- **5 Mode-Specific Retrieval Misses** (`q01` and `q02` under `bm25`; `q06`, `q10`, `q41` under `dense`), illustrating why hybrid + reranking is necessary.

---

## Detailed Failure Cases (12 Real Examples)

### 1. `q25` — False Refusal Due to Vocabulary Gap (`hybrid_rerank`, `chunk=500`)
- **Question**: *"Is bank introduction required from existing account holders when opening a new bank account?"*
- **Expected Answer**: No. REs must ensure that introduction is not sought while opening accounts.
- **Actual Answer**: `I could not find this in the documents` (False Refusal)
- **Expected Source**: Page 22
- **Retrieved Sources (`chunk=500`)**: Pages `[33, 61, 48, 32, 41]`
- **Failure Category**: Poor semantic retrieval / Keyword mismatch
- **Root Cause**: Paragraph 13(g) on Page 22 uses concise regulatory phrasing (*"REs shall ensure that introduction is not to be sought while opening accounts"*), without mentioning *"bank introduction"* or *"existing account holders"*. At 500 tokens, Page 22 contains multiple CIP sub-clauses, diluting its cosine similarity compared to Pages 32/33/61 which discuss account opening frequently.
- **Proposed Improvement**: Reduce chunk size from `500` to `300` tokens so Paragraph 13(g) stays tightly focused.
- **Tested?**: **Yes** (retrieval sweep measured `chunk=300` vs `500`).
- **Before/After Metrics**: Under `hybrid_rerank`, `Recall@5` for `q25` improved from `0.0` (`False`, Page 22 absent from top 5) at `chunk=500` to `1.0` (`True`, Page 22 ranked **#1**) at `chunk=300`.

### 2. `q54` — False Refusal Due to Lexical Variant + Chunk Dilution (`hybrid_rerank`, `chunk=500`)
- **Question**: *"Can a Regulated Entity restrict account operations solely because a Suspicious Transaction Report (STR) has been filed?"*
- **Expected Answer**: No. REs shall not put any restriction on operations in the accounts merely on the basis of the STR filed.
- **Actual Answer**: `I could not find this in the documents` (False Refusal)
- **Expected Source**: Page 51
- **Retrieved Sources (`chunk=500`)**: Pages `[61, 66, 52, 19, 76]`
- **Failure Category**: Incorrect ranking / Incorrect chunk boundaries
- **Root Cause**: The term `"STR"` appears across many pages (`19, 52, 61, 66, 76`), while Page 51 uses `"restriction"` / `"merely"` rather than `"restrict"` / `"solely"`. At `chunk=500`, Page 51 ranked outside top 5 (`RR = 0.1429` at rank #7 in top-10).
- **Proposed Improvement**: Use `chunk_size=300` (and optionally stem/lemmatize queries in BM25).
- **Tested?**: **Yes** (measured in retrieval sweep).
- **Before/After Metrics**: Switching `chunk=500 -> 300` raised `q54` `Recall@5` from `False` (`RR=0.1429`) to `True` (`RR=1.0`, Page 51 ranked **#1**).

### 3. `q35` — False Refusal Due to Cross-Page Section Split (`hybrid_rerank`, `chunk=500`)
- **Question**: *"At what balance and annual credit thresholds must an NBFC notify a simplified-procedure account holder to submit full KYC documents?"*
- **Expected Answer**: When the balance reaches Rs. 40,000 or total credits in a year reach Rs. 80,000.
- **Actual Answer**: `I could not find this in the documents` (False Refusal)
- **Expected Source**: Page 34
- **Retrieved Sources (`chunk=500`)**: Pages `[34, 33, 48, 44, 43]`
- **Failure Category**: Incorrect chunk boundaries (cross-page header loss)
- **Root Cause**: Paragraph 24 (*"Simplified procedure for opening accounts by Non-Banking Finance Companies (NBFCs)"*) begins on Page 33 (`24(a)-(c)`) and continues onto Page 34 (`24(d)-(h)`). Because chunks are scoped strictly per page to preserve exact page numbers, chunk `p0034_c0048` on Page 34 contains the Rs. 40,000 / Rs. 80,000 rule **without** the word `"NBFC"`, while the Page 33 chunk contains `"NBFC"` without the Rs. 40,000 / Rs. 80,000 thresholds. Gemini refused because neither passage alone explicitly linked `"NBFC"` to `"forty thousand"`.
- **Proposed Improvement**: Prepend active section/paragraph heading metadata (e.g., `[Section: Paragraph 24 - NBFC Simplified Procedure]`) as contextual header text during chunking without altering `page_number`.
- **Tested?**: No (proposed for next iteration).

### 4. `q38` — False Refusal on Multi-Page List Split (`hybrid_rerank`, `chunk=500`)
- **Question**: *"What documents must be obtained when opening a bank account for a company?"*
- **Expected Answer**: Certified copies of Certificate of Incorporation, MOA/AOA, company PAN, Board resolution & PoA, paragraph 16 docs for BOs/signatories, senior management names, and registered/principal business address.
- **Actual Answer**: `I could not find this in the documents` (False Refusal)
- **Expected Source**: Pages `[35, 36]`
- **Retrieved Sources (`chunk=500`)**: Pages `[41, 33, 48, 36, 32]`
- **Failure Category**: Incorrect ranking / Incorrect chunk boundaries
- **Root Cause**: Paragraph 30 starts at the bottom of Page 35 (items `a–d`) and wraps onto Page 36 (items `e–g`). At `chunk=500`, Page 35's bottom chunk was dominated by Sole Proprietary Firm rules (`28–29`) and missed top-5, leaving only Page 36 (which lacks the word `"company"` in `e–g`).
- **Proposed Improvement**: Use `chunk_size=300` (plus section heading carry-over).
- **Tested?**: **Yes** (retrieval sweep at `chunk=300`).
- **Before/After Metrics**: Switching `chunk=500 -> 300` retrieved **both** Page 35 (`Rank #1`) and Page 36 (`Rank #5`) in `[35, 33, 41, 48, 36]`, lifting `RR` from `0.25` to `1.0`.

### 5. `q62` — Table Column Misalignment in Annex IV (`hybrid_rerank`, `chunk=500`)
- **Question**: *"In Annex IV, how do Ultimate Beneficial Owner (UBO) list and identity proof requirements differ across FPI Category I, Category II, and Category III?"*
- **Expected Answer**: UBO List is Exempted* for Category I and Mandatory for Category II and III; UBO Proof of Identity is Exempted* for Category I and II and Mandatory for Category III.
- **Actual Answer**: *"For the Ultimate Beneficial Owner (UBO) list, FPI Category I is exempted, while Category II and Category III have mandatory requirements. For the UBO proof of identity, FPI Category I is also exempted, while Category II and III have mandatory requirements."* (Misstated Category II Proof of Identity; `faithfulness=0.5385`)
- **Expected Source**: Page 95
- **Retrieved Sources**: Pages `[95, 94, 38, 6, 46]`
- **Failure Category**: Table extraction problems
- **Root Cause**: `pypdf` extracts multi-column table cells sequentially without column delimiters (`Proof of Identity Exempted * Exempted * Mandatory`) and Page 95 lacks the column header row (`Category I | Category II | Category III`), which sits on Page 94. Without explicit pipe-separated Markdown table structure, the LLM misread the middle `Exempted *` column for Category II.
- **Proposed Improvement**: Add layout-aware table extraction (e.g., `pdfplumber` converting detected PDF tables to Markdown tables with repeated headers across page breaks).
- **Tested?**: No (documented in `docs/decisions.md` and `README.md` limitations).

### 6. `q07` — Partial Answer Missing First Page of Multi-Page Comparison (`hybrid_rerank`, `chunk=500`)
- **Question**: *"How does the Beneficial Owner ownership threshold differ between a partnership firm and an unincorporated association or body of individuals?"*
- **Expected Answer**: Partnership firm: >10% of capital or profits; Unincorporated association/body of individuals: >15% of property, capital, or profits.
- **Actual Answer**: Stated the 15% threshold for unincorporated association, then added *"The provided passages do not specify a numerical ownership threshold for a beneficial owner in the case..."* (`faithfulness=0.76`)
- **Expected Source**: Pages `[5, 6]`
- **Retrieved Sources**: Pages `[6, 37, 88, 89, 36]`
- **Failure Category**: Incorrect ranking / Multi-page context gap
- **Root Cause**: Page 6 ranked #1 because it mentions unincorporated associations directly, whereas Page 5 (containing the 10% partnership BO threshold at `3(a)(iv)(b)`) failed to enter top 5 against legal entity CDD chunks on Pages 36–37 and UAPA/WMD pages 88–89.
- **Proposed Improvement**: Query decomposition / multi-query retrieval for comparative questions ("A vs B"), or increasing `top_k` to 8 for `similar_terminology` queries.
- **Tested?**: No.

### 7. `q14` — Valid Alternative Page Cited (Annotation Coverage Gap)
- **Question**: *"What transaction amount triggers Customer Due Diligence (CDD) for an occasional transaction?"*
- **Expected Answer**: Equal to or exceeding rupees fifty thousand.
- **Actual Answer**: *"An occasional transaction of an amount equal to or exceeding rupees fifty thousand... triggers customer due diligence."* (Factually correct, `faithfulness=0.95`, `cit_ok=False` against `[11]`)
- **Expected Source**: `[11]`
- **Retrieved / Cited Sources**: Retrieved `[22, 24, 39, 45, 1]`, Cited `[22]`
- **Failure Category**: Citation mismatch (duplicate regulatory clause across pages)
- **Root Cause**: Page 22 (Paragraph 14, CIP) repeats nearly verbatim the Rs. 50,000 occasional transaction clause defined on Page 11 (`3(b)(v)`). The generated answer and citation (`Page 22`) were actually **valid and faithful**, but `expected_pages` in the golden dataset only listed `[11]`.
- **Proposed Improvement**: Expand golden `expected_pages` annotations to include all authoritative duplicate occurrences (`[11, 22]`).
- **Tested?**: Identified via audit of `per_question_e2e.json`.

### 8. `q01` — BM25 Miss on Cover Page Title/Reference (`bm25`, `chunk=500`)
- **Question**: *"What is the Master Direction reference number and original issue date of the RBI KYC Direction?"*
- **Expected Source**: `[1]`
- **Retrieved Sources (`bm25`, `chunk=500`)**: Pages `[63, 72, 67, 71, 54]`
- **Failure Category**: Keyword mismatch / IDF dilution
- **Root Cause**: Terms like `"Master"`, `"Direction"`, `"RBI"`, `"KYC"`, `"Date"` appear frequently across body sections and footnote amendments on Pages 54–72, giving those dense pages higher BM25 TF-IDF scores than the concise cover header on Page 1.
- **Proposed Improvement**: Use `hybrid_rerank` (where dense + cross-encoder surfaces Page 1 at **Rank #1**).
- **Tested?**: **Yes** (measured in retrieval sweep and E2E: `hybrid_rerank` ranked Page 1 at **#1**).

### 9. `q02` — BM25 Miss on Latest Amendment Date (`bm25`, `chunk=500`)
- **Question**: *"What is the latest update date shown on the cover page of the Master Direction?"*
- **Expected Source**: `[1]`
- **Retrieved Sources (`bm25`, `chunk=500`)**: Pages `[13, 107, 43, 58, 41]`
- **Failure Category**: Keyword mismatch / Repeated header/footnote noise
- **Root Cause**: Footnotes across the entire 107-page document repeat amendment dates (`2025`, `Updated`, `circular`), causing Page 1's amendment list to lose to footnote-heavy pages under pure lexical frequency.
- **Proposed Improvement**: Use `hybrid_rerank` (`Page 1` ranked **#1** in E2E `q02`).
- **Tested?**: **Yes**.

### 10. `q06` — Dense Miss on Exact Numeric Ownership Percentage (`dense`, `chunk=500`)
- **Question**: *"What ownership percentage defines controlling ownership interest for a Beneficial Owner in a company?"*
- **Expected Source**: `[5]`
- **Retrieved Sources (`dense`, `chunk=500`)**: Pages `[6, 79, 38, 7, 47]`
- **Failure Category**: Poor semantic retrieval
- **Root Cause**: `all-MiniLM-L6-v2` embeddings map `"Beneficial Owner"` broadly to Page 6 (trust/association BO), Page 38 (Part IV BO), and Page 79 (UAPA BO) without distinguishing `"company"` + `"controlling ownership interest"` on Page 5.
- **Proposed Improvement**: Use `bm25` or `hybrid_rerank` (which matches `"controlling ownership interest"` directly).
- **Tested?**: **Yes** (`chunk=500` `bm25` and `hybrid_rerank` both hit Page 5 in top 5).

### 11. `q10` — Dense Miss on Exact Phrase "latitude and longitude" (`dense`, `chunk=500`)
- **Question**: *"What location metadata must be captured alongside the live photo during Digital KYC?"*
- **Expected Source**: `[7]`
- **Retrieved Sources (`dense`, `chunk=500`)**: Pages `[71, 59, 58, 41, 40]`
- **Failure Category**: Poor semantic retrieval
- **Root Cause**: Dense retrieval ranked Page 71 (Annex I Digital KYC procedure, which mentions `"GPS coordinates"` and `"live photograph"`) above Page 7 (the formal Definition `3(a)(viii)` specifying `"latitude and longitude"`).
- **Proposed Improvement**: Use `hybrid_rerank` (which surfaces both Page 71 and Page 7 in top 2, and `q10` passed E2E citing Page 7!).
- **Tested?**: **Yes**.

### 12. `q58` — Dense & Hybrid Miss on Instrument Validity Period (`dense` / `hybrid`, `chunk=500`)
- **Question**: *"What is the validity period for presenting cheques, drafts, pay orders, or banker's cheques for payment?"*
- **Expected Source**: `[60]`
- **Retrieved Sources (`dense`, `chunk=500`)**: Pages `[69, 61, 33, 58, 86]`
- **Failure Category**: Poor semantic retrieval / RRF ranking tie
- **Root Cause**: Dense retrieval confused `"at-par cheques"` (Page 69) and `"Account Payee Cheques"` (Page 61) with `"presenting payment instruments"` (Paragraph 58 on Page 60). In `hybrid`, Page 60 sat at rank #6 just outside top 5.
- **Proposed Improvement**: Apply Cross-Encoder reranking (`hybrid_rerank`), which directly compares the query against `"Period for presenting payment instruments... three months"`.
- **Tested?**: **Yes** (`hybrid_rerank` passed E2E `q58` with `cit_ok=True`, `faith=1.00`!).
