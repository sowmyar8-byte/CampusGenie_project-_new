# Invention Disclosure & Provisional Specification Draft: CampusGenie

> **Legal Notice:** This document is a technical **invention disclosure and provisional-style specification draft** prepared for academic review and preliminary patentability discussion only. It does **not** constitute legal advice, a freedom-to-operate opinion, or a ready-to-file patent application. A qualified patent attorney or registered patent agent must review prior art, jurisdictional eligibility (e.g., India Patents Act Section 3(k) computer-programme-per-se considerations, USPTO *Alice* framework), claim scope, and filing formalities before any submission to an intellectual property office.

---

## 1. Title of Invention

**System and Method for Offline-First Multilingual Grounded Document Question Answering with Hybrid Retrieval, Repetition-Guarded Streaming, Conditional OCR Fallback, and Automated Calendar Deadline Synthesis**

---

## 2. Field of Invention

The present disclosure relates generally to natural language processing and information retrieval systems, and more particularly to privacy-preserving, locally executed Retrieval-Augmented Generation (RAG) computing architectures for multilingual question answering over heterogeneous institutional document collections containing digital and scanned documents.

---

## 3. Background of the Invention

Organizations such as universities frequently publish governing regulations, handbooks, and ad-hoc circulars across mixed formats (digital text, searchable PDFs, and scanned physical notices). Existing conversational assistant solutions exhibit several technical limitations:

1. **Cloud dependency and data exposure:** Routing institutional queries and proprietary or internal draft documents to remote third-party inference APIs introduces latency variability, recurring cost, and data-governance exposure.
2. **Fabrication of policy details:** General-purpose generative models trained on broad web corpora produce plausible-sounding yet factually incorrect rules, dates, or numerical thresholds when institutional context is absent or poorly retrieved.
3. **Failure on exact acronyms combined with semantic paraphrases:** Dense-only vector search often overlooks exact short acronyms (e.g., grading or assessment codes), while keyword-only search fails on paraphrased natural-language queries.
4. **Scanned-document gaps without external OS binaries:** Traditional OCR pipelines require system-level binaries (e.g., Poppler, Tesseract), complicating cross-platform local deployment.
5. **Multilingual instability in small local LLMs:** Running compact local models for low-resource Indic scripts (e.g., Kannada, Devanagari) frequently produces poor cross-lingual retrieval recall and degenerate token-repetition loops during streaming output.
6. **Passive text outputs:** Students receiving date-sensitive answers must manually transcribe deadlines into calendar tools.

---

## 4. Summary of the Invention

The disclosed system (**CampusGenie**) addresses these technical problems through an integrated local computing pipeline comprising:

1. **Conditional Page-Level Pure-Python OCR Ingestion (`ingest.py`):** Digital PDFs are extracted natively first; OCR rendering (via `pypdfium2` at high scale) and inference (via optional `rapidocr-onnxruntime` or `easyocr`) are triggered *only* for individual pages containing fewer than a configurable non-whitespace character threshold (25 characters), bounded by `OCR_MAX_PAGES`, with regex normalization of OCR ordinal artifacts and atomic index swaps (`os.replace`).
2. **Safe Staged Live Document Re-Indexing (`app.py`):** Uploaded documents undergo extension allowlisting, size validation, and extraction verification inside an isolated temporary staging directory with backup/restore rollback prior to replacing any live corpus file or rebuilding the shared in-memory index under mutual-exclusion locks.
3. **Two-Stage Hybrid Retrieval with Dual-Gate Trust Filtering (`rag.py`):** Normalized dense cosine similarity and BM25 sparse scores are combined via Reciprocal Rank Fusion (`k=60`). Candidates are gated by semantic similarity (`MIN_SCORE`) or top-3 lexical rank, then re-scored by a Cross-Encoder with a minimum logit threshold (`-2.0`).
4. **Script-Aware Cross-Lingual Retrieval & Guarded Streaming (`rag.py`):** Non-English Indic queries (Kannada, Devanagari) are automatically detected by Unicode range, translated into a single-line English search query prior to hybrid retrieval (with safe fallback on invalid translation), and answered in the target script with a strict English refusal sentinel mapped to a localized abstention response. Streaming generation monitors a sliding tail buffer for repeating substring loops (1–6 characters repeated 4 consecutive times) and aborts cleanly to prevent degraded output.
5. **Deterministic Zero-LLM-Cost Post-Processing (`rag.py`, `app.py`):** Concrete dates and deadline titles are extracted from grounded answers via multi-pattern regex parsing and exposed as both Google Calendar template URLs and dynamically generated RFC 5545 `.ics` files embedding a 24-hour `VALARM` reminder. Topic-matched follow-up questions are generated in the active language without additional LLM invocations.

---

## 5. Preliminary Patentability & Novelty Assessment

> **Candid Assessment:** Individual building blocks used in CampusGenie—BM25, dense bi-encoder retrieval, Reciprocal Rank Fusion, Cross-Encoder reranking, OCR, SSE streaming, regex date parsing, and `.ics` generation—are **well-known prior art**. Consequently, broad claims directed to "a RAG chatbot" or "hybrid search with reranking" would almost certainly be rejected for lack of novelty or inventive step.

### Potentially Differentiating Technical Combinations (Subject to Formal Prior-Art Search)
1. **Atomic temp-staged ingestion with conditional per-page OCR threshold and rollback** coupled with synchronized hot-reloading of dual dense/sparse in-memory indices and query-embedding cache invalidation.
2. **Real-time streaming Indic-script repetition-loop detection coupled with refusal-sentinel abstention mapping**, where a compact local model produces an English abstention marker that intercepts output before localized fallback emission and source suppression.
3. **Integrated offline cross-lingual translate-retrieve-stream + zero-LLM-cost deadline-to-RFC-5545 synthesis** operating under constrained local compute budgets.

### Jurisdictional Eligibility Considerations
- **India (Section 3(k), Patents Act, 1970):** Software inventions must demonstrate a concrete *technical effect* or *technical contribution* beyond a computer programme per se or business method. Claims should emphasize memory-safety/atomic index consistency, OCR resource gating, streaming loop interruption, and measurable hardware/latency efficiency once benchmarked.
- **United States (*Alice* / 35 U.S.C. § 101):** Claims should focus on specific technical improvements to computer functionality rather than abstract information retrieval or administrative Q&A workflows.

---

## 6. Brief Description of System Architecture (Figure References)

When preparing formal patent drawings, the following conceptual figures are recommended:

- **FIG. 1 (Overall System Architecture):** Block diagram showing client browser interface, Flask API server (`app.py`), document ingestion/OCR module (`ingest.py`), hybrid retrieval/reranking engine (`rag.py`), local index files (`index/`), local LLM runtime (Ollama), and optional cloud LLM fallback.
- **FIG. 2 (Hybrid Retrieval & Confidence Flow):** Flowchart detailing query rewriting, Unicode script detection, English query translation, parallel dense cosine + BM25 scoring, RRF fusion, dual-gate threshold filtering, Cross-Encoder reranking, and confidence tier assignment.
- **FIG. 3 (Guarded Multilingual Streaming Flow):** Sequence diagram illustrating SSE streaming, tail-buffer repetition-loop inspection, first-sentence refusal-sentinel detection, localized fallback substitution, and source card suppression.
- **FIG. 4 (Staged Live Upload & Atomic Index Update):** Flowchart depicting temp-directory staging, conditional per-page OCR fallback, chunk validation, backup/restore rollback, atomic `os.replace` index commit, and thread-safe in-memory reload with LRU cache clearing.

---

## 7. Illustrative Draft Claims (Preliminary — Attorney Review Required)

### Independent Claim (System)
1. A local computing system for grounded multilingual question answering over a heterogeneous document corpus, the system comprising:
   - a non-transitory storage storing a document corpus and a synchronized index comprising normalized dense vector embeddings and chunk metadata;
   - an ingestion engine configured to extract text natively from digital document pages, conditionally invoke an optional image-rendering and optical character recognition (OCR) backend exclusively for individual pages whose non-whitespace extracted character count falls below a predetermined threshold and up to a per-document page limit, validate uploaded documents within an isolated temporary staging area prior to modifying the document corpus, atomically replace index files upon validation, and reload an in-memory dense matrix and sparse BM25 structure while clearing a query-embedding cache;
   - a hybrid retrieval engine configured to detect non-English script in an input query via Unicode character ranges, generate a single-line English search query prior to retrieval, fuse ranked dense-similarity candidates and sparse BM25 candidates using Reciprocal Rank Fusion, filter candidates using a semantic threshold combined with top-ranked lexical overrides, and rerank retained candidates with a Cross-Encoder model enforcing a minimum relevance logit;
   - a streaming generation controller configured to invoke a local language model selected according to the active language, monitor emitted output tokens within a trailing window for repeating substring loops, abort output upon loop detection, inspect a first sentence of the completed output against a refusal pattern, and suppress source citations while emitting a localized abstention message when ungrounded; and
   - a deterministic post-processing module configured to parse explicit calendar dates from grounded output using regular expressions and serve RFC 5545 calendar files comprising a reminder alarm.

### Dependent Claims (Sketch)
2. The system of claim 1, wherein the non-English script detection identifies Kannada characters (`U+0C80–U+0CFF`) and Devanagari characters (`U+0900–U+097F`), and wherein a multilingual local language model is selected separately from a default English local language model.
3. The system of claim 1, wherein the ingestion engine backs up an existing corpus file sharing the sanitized filename of a validated upload and restores the backed-up file if index reconstruction fails.
4. The system of claim 1, wherein the trailing-window repetition detector flags any substring of length 1 to 6 characters repeated 4 consecutive times within the final 24 characters of the generated text.
5. The system of claim 1, wherein confidence tiers are derived from the top Cross-Encoder score when reranking is enabled, and from dense cosine similarity thresholds when reranking is disabled.
6. The system of claim 1, wherein the OCR fallback normalizes spurious punctuation or character prefixes adjacent to ordinal date tokens prior to chunking.
7. The system of claim 1, wherein administrative endpoints for uploading, deleting, and reloading documents verify an optional shared secret token using a constant-time comparison function.

---

## 8. Recommended Next Steps Before Filing
1. Commission a formal **prior-art search** covering hybrid RAG, Indic translate-retrieve pipelines, streaming loop guards, and atomic RAG ingestion.
2. Execute `python evaluate.py` and document **reproducible empirical evidence** (latency, memory footprint, abstention rate, OCR vs. non-OCR recall).
3. Consult a **registered patent attorney** (or your university's Technology Transfer / IPR Cell) to decide whether to file a provisional specification, publish solely as an academic paper, or release under an open-source license (noting that public disclosure on GitHub/YouTube prior to filing can destroy novelty in many jurisdictions!).

> **Important Timing Warning:** Do **not** publish the repository or YouTube demo publicly *before* consulting your IPR cell / patent attorney if you intend to seek patent protection, because public disclosure may start a grace-period clock or bar patentability outside jurisdictions with grace periods.
