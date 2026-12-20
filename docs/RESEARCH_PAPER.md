# CampusGenie: An Offline-First Hybrid Retrieval-Augmented Generation Assistant for Multilingual University Policy Question Answering

> **Manuscript Format:** IEEE/ACM-style structured research draft  
> **Note on Experimental Values:** Only verified repository artifacts (corpus size, index dimensions, model names, hyperparameters, and benchmark schema) are reported as concrete numbers. Unmeasured evaluation metrics are explicitly marked `TBD` pending execution of `python evaluate.py`.

---

## Abstract

Students and staff at higher education institutions frequently consult fragmented academic handbooks, regulations, and scanned circulars for time-sensitive policy information. General-purpose Large Language Models (LLMs) are prone to hallucinating institution-specific rules and often rely on external cloud APIs that introduce recurring cost and data-privacy concerns. We present **CampusGenie**, a locally deployable, offline-first Retrieval-Augmented Generation (RAG) system designed for university policy question answering across English, Kannada (`ಕನ್ನಡ`), and Hindi (`हिन्दी`). CampusGenie integrates dense semantic search (384-dimensional normalized SentenceTransformer embeddings), sparse BM25 lexical matching (`k1=1.5`, `b=0.75`), Reciprocal Rank Fusion (`k=60`), and Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`), paired with local Ollama inference (`llama3.2` for English and `gemma3:4b` for Kannada/Hindi). To improve reliability in low-resource scripts and scanned-document workflows, the system incorporates optional page-level OCR fallback (`pypdfium2` + `rapidocr-onnxruntime`), first-sentence abstention detection, tail repetition-loop interruption, confidence tiering, localized follow-up recommendation, and zero-LLM-cost deadline extraction with RFC 5545 iCalendar export. An automated evaluation suite of 32 curated test queries (27 answerable, 5 unanswerable) is provided; empirical benchmark results are designated `TBD` pending live execution.

## Keywords

Retrieval-Augmented Generation (RAG), Hybrid Retrieval, Reciprocal Rank Fusion, Cross-Encoder Reranking, Multilingual Question Answering, Privacy-Preserving AI, Higher Education Assistants, Local LLMs.

---

## 1. Introduction

Higher education institutions govern student progression through dense, periodically revised policy documents covering attendance thresholds, condonation procedures, Continuous Internal Assessment (CIA), Semester End Examinations (SEE), grading scales, admission eligibility, curriculum schemes, and campus services. These records are frequently distributed across heterogeneous formats—plain text summaries, digital PDFs, and scanned physical circulars—creating friction for students seeking immediate, authoritative answers.

While commercial conversational AI systems demonstrate fluent natural-language interaction, deploying them directly for university advisement presents three fundamental challenges: (1) **factual unreliability**, where parametric LLMs fabricate institutional numbers, dates, or eligibility rules; (2) **privacy and operational cost**, where routing institutional documents and student questions through third-party APIs creates governance and budget barriers; and (3) **linguistic and modal mismatch**, where non-English speakers and scanned image-only circulars remain poorly served by English-only, text-only pipelines.

In this paper, we describe the design and implementation of **CampusGenie**, an open-source, locally hosted academic assistant built around grounded hybrid RAG. Rather than relying solely on cloud models, CampusGenie executes vector indexing, lexical retrieval, neural reranking, optional OCR, and LLM inference on local hardware. The system is tailored for Dayananda Sagar University (DSU) policy corpora while remaining institution-agnostic through a live document ingestion pipeline.

### Contributions
1. A modular, privacy-preserving RAG architecture combining dense embeddings, BM25, Reciprocal Rank Fusion, and Cross-Encoder reranking with strict evidence thresholding and grounded abstention.
2. A multilingual query-to-index pipeline supporting English, Kannada, and Hindi via Unicode script detection, single-line English search-query translation, localized refusal fallbacks, and real-time repetition-loop detection during streaming generation.
3. A safe, atomic live Knowledge Base management workflow with optional page-level OCR fallback (`pypdfium2` + `rapidocr-onnxruntime`/`easyocr`) and temp-staged upload validation with backup/restore rollback.
4. A zero-LLM-cost deadline extraction and RFC 5545 `.ics` / Google Calendar export subsystem paired with topic-mapped multilingual follow-up generation.

---

## 2. Related Work

**Retrieval-Augmented Generation (RAG):** Lewis et al. introduced RAG to ground neural text generation in non-parametric document memories, reducing hallucinations in knowledge-intensive tasks. Production educational assistants increasingly adopt RAG to keep institutional answers synchronized with updated handbooks without retraining model weights.

**Hybrid Sparse–Dense Retrieval:** Dense bi-encoder models such as Sentence-BERT and BGE capture semantic similarity across paraphrases, yet can underperform on exact domain acronyms, course codes, or administrative labels (`NE`, `CIA`, `SEE`, `CGPA`). Classical probabilistic lexical models such as BM25 excel at exact term matching. Reciprocal Rank Fusion (RRF) combines ranked lists without requiring cross-metric score calibration.

**Two-Stage Neural Reranking:** Cross-Encoders (e.g., `ms-marco-MiniLM-L-6-v2`) jointly encode query–passage pairs via full self-attention, offering substantially stronger relevance discrimination than cosine similarity over independent bi-encoder vectors, albeit at higher latency. Applying Cross-Encoder scoring only to a small RRF candidate pool (`CANDIDATES=12`) balances precision and interactive responsiveness.

**Multilingual Cross-Lingual Retrieval:** When institutional source documents are written exclusively in English, querying them directly with Indic-script embeddings (Kannada or Devanagari) degrades recall under English-centric bi-encoders. Translate-then-retrieve strategies bridge this gap while allowing generation to occur in the user's preferred script.

---

## 3. Proposed Methodology and Architecture

### 3.1 Document Ingestion and Optional OCR Fallback
Approved documents (`.pdf`, `.txt`, `.md`) located in `data/` are processed by `ingest.py`:
- **Optional Header Parsing:** Extracts `TITLE:` and `SOURCE:` metadata lines when present.
- **Page-Level PDF Extraction & OCR Trigger:** Uses `pypdf` to extract page text and checks encryption. If a PDF page yields fewer than 25 non-whitespace characters, and the optional OCR stack (`pypdfium2` with `rapidocr-onnxruntime` or `easyocr`) is installed, the page is rendered at `scale=3.0` and passed through OCR (capped at `OCR_MAX_PAGES=15` per file). Common OCR artifacts preceding ordinal dates (e.g., `j1st`, `|1st`) are normalized with regular expressions.
- **Structure-Preserving Chunking:** Text is segmented into paragraphs (`\n\n`), falling back to single newlines or sentences when paragraph breaks are absent, and grouped up to `MAX_WORDS=160` with `OVERLAP=25` words for sliding-window splits.
- **Atomic Persistence:** Normalized embeddings (`float32`) and chunk metadata are written to temporary files and swapped into `index/embeddings.npy` and `index/chunks.json` via `os.replace()`.

### 3.2 Multilingual Preprocessing and Query Rewriting
Incoming requests specify an optional `lang` (`en`, `kn`, `hi`). If `lang == "en"`, Unicode script inspection (`[\u0C80-\u0CFF]` for Kannada; `[\u0900-\u097F]` for Devanagari/Hindi) overrides the language code automatically when Indic script is detected. Multi-turn follow-ups are rewritten into standalone questions using the last 4 history turns. Non-English queries are translated into a concise single-line English search query using the local LLM; invalid or empty translations safely fall back to the original query.

### 3.3 Hybrid Retrieval and Cross-Encoder Reranking
Given a search query $q$, CampusGenie computes:
1. **Dense Retrieval:** Cosine similarity over L2-normalized 384-dimensional chunk embeddings ($s_{\text{dense}} = \mathbf{V} \cdot \mathbf{e}_q$), cached via an LRU cache (`maxsize=128`).
2. **Sparse Retrieval (BM25):** Term-frequency/inverse-document-frequency scoring over tokenized, stopword-filtered chunk titles and bodies with $k_1 = 1.5$ and $b = 0.75$.
3. **Reciprocal Rank Fusion:** Combines the top `CANDIDATES=12` dense hits and positive-scoring BM25 hits:
   $$\text{RRF}(d) = \sum_{r \in \{r_{\text{dense}}, r_{\text{bm25}}\}} \frac{1}{60 + r(d)}$$
4. **Threshold Filtering:** Candidates are retained if $s_{\text{dense}}(d) \ge \tau_{\text{min}}$ (`MIN_SCORE=0.22`) or if $d$ appears in the top 3 BM25 results.
5. **Cross-Encoder Reranking:** Retained candidates (up to `CANDIDATES=12`) are scored by `cross-encoder/ms-marco-MiniLM-L-6-v2`. Passages scoring below `-2.0` are discarded, and up to `TOP_K=5` passages proceed to generation.

### 3.4 Grounded Generation, Abstention, and Streaming Guards
Generation runs via Ollama (`/api/chat`, `temperature=0.2` for EN, `0.3` for KN/HI, `repeat_penalty=1.15` for EN, `1.2` for KN/HI, `top_p=0.9`, `num_predict=500`), or optionally via the Anthropic Messages API when `LLM_PROVIDER=anthropic`. Guardrails include:
- **Zero-evidence abstention:** If no passages pass threshold filtering, the LLM is not called and a localized fallback is emitted immediately.
- **First-sentence refusal detection:** A compiled regular expression (`REFUSAL_RE`) checks only the first sentence of the response to distinguish true refusals from valid answers mentioning an unavailable sub-detail later on.
- **Repetition-loop interruption:** During SSE token streaming, `_has_repetition()` checks whether the last 24 characters contain any 1–6 character motif repeated 4 consecutive times, aborting degenerate Indic-script loops cleanly.
- **Confidence mapping:** Derived from top Cross-Encoder score (`high >= 1.0`, `medium >= -0.5`, `low >= -2.0`), with cosine-score fallback thresholds (`0.55` / `0.38` / `MIN_SCORE`) when reranking is disabled.

### 3.5 Zero-LLM-Cost Post-Processing
- **Follow-up chips:** Matches retrieved context and query tokens against curated topic dictionaries in English, Kannada, and Hindi (`TOPIC_FOLLOWUPS*`), filtering out overly similar suggestions (`token overlap > 0.65`).
- **Calendar export:** Regex extractors parse explicit dates (years `2020–2029`) from the generated answer, infer titles from keyword cues (exam fee, makeup exam, registration, submission), and synthesize Google Calendar template URLs plus RFC 5545 `.ics` downloads with a 24-hour `VALARM` reminder (`TRIGGER:-P1D`).

---

## 4. Experimental Setup and Results

### 4.1 Corpus and Benchmark Dataset
| Artifact | Verified Specification |
|---|---|
| Corpus size (`data/`) | 8 files (1 PDF circular + 7 `.txt` policy summaries) |
| Indexed chunks (`index/chunks.json`) | 21 chunks (2–4 chunks per file) |
| Embedding matrix (`index/embeddings.npy`) | Shape `(21, 384)`, dtype `float32` |
| Configured `EMBED_MODEL` | `.env`: `sentence-transformers/all-MiniLM-L6-v2` (code default: `BAAI/bge-small-en-v1.5`) |
| Reranker (`RERANK_MODEL`) | `cross-encoder/ms-marco-MiniLM-L-6-v2` (`min_rerank_score=-2.0`) |
| Local LLMs (`OLLAMA_MODEL` / `MULTILINGUAL_MODEL`) | `llama3.2` (EN), `gemma3:4b` (KN, HI) |
| Benchmark suite (`tests.json`) | 32 queries (27 answerable, 5 unanswerable out-of-scope traps) |

### 4.2 Quantitative Evaluation (Pending Live Run)
`results.csv` is not present in the current repository snapshot. To avoid reporting unverified figures, all empirical metrics are recorded as `TBD` pending execution of `python evaluate.py`:

| Evaluation Metric | Hybrid + Rerank (Default) | Dense-Only Baseline (Ablation) | Notes |
|---|:---:|:---:|---|
| Answerable questions answered (/27) | `TBD` | `TBD` | Fill from `evaluate.py` stdout / `results.csv` |
| Top-1 source accuracy (/27) | `TBD` | `TBD` | `source_correct_top1` column |
| Source in retrieved top-K (/27) | `TBD` | `TBD` | `source_in_results` column |
| Unanswerable correctly refused (/5) | `TBD` | `TBD` | `fallback_correct` where `should_answer=false` |
| Median latency (s) | `TBD` | `TBD` | `latency_s` column |
| Mean relevance (1–5) | `TBD` | `TBD` | Manual rubric scoring |
| Mean factual consistency (1–5) | `TBD` | `TBD` | Manual rubric scoring |
| Mean completeness (1–5) | `TBD` | `TBD` | Manual rubric scoring |

### 4.3 Recommended Ablation Protocol
1. Run `python evaluate.py` with `USE_HYBRID=true, USE_RERANKER=true` (full pipeline).
2. Run with `USE_HYBRID=false, USE_RERANKER=false` (dense-only baseline).
3. Run with `USE_HYBRID=true, USE_RERANKER=false` (RRF without Cross-Encoder).
4. Evaluate a parallel Kannada and Hindi test set against `gemma3:4b` to measure cross-lingual retrieval drop and native-script fidelity.

---

## 5. Discussion and Limitations

- **Corpus scale vs. index design:** Full-index rebuilds using NumPy matrices are instantaneous for 21 chunks, but larger multi-department corpora (tens of thousands of pages) will benefit from incremental vector databases.
- **English-centric retrieval bottleneck:** Translating Indic queries to English leverages strong English retrievers, yet translation errors or domain-specific transliterations can still reduce recall prior to reranking.
- **Evaluation coverage:** The included 32-question `tests.json` focuses on English queries from 7 text policy documents; systematic benchmarks for scanned OCR circulars, multi-turn follow-ups, and Kannada/Hindi queries remain future work.
- **Temporal parsing scope:** Regex date extraction targets explicit `202x` years and does not resolve relative temporal references or time-of-day windows.
- **Runtime environment sensitivity:** Optional OCR via `rapidocr-onnxruntime` depends on prebuilt `onnxruntime` wheels, making Python 3.11/3.12 advisable on Windows deployments.

---

## 6. Conclusion and Future Work

CampusGenie demonstrates that university policy question answering can be delivered through an offline-first, privacy-preserving hybrid RAG architecture without mandatory cloud API dependencies. By combining dense embeddings, BM25 keyword fusion, Cross-Encoder reranking, strict abstention guardrails, multilingual query translation, optional scanned-PDF OCR, and zero-LLM-cost deadline exports, the system provides a practical foundation for trustworthy institutional assistants.

Future work will execute and publish full ablation metrics from `evaluate.py`, expand multilingual and OCR benchmark suites, replace full-index rebuilds with incremental vector indexing, and add role-based administrative workflows.

---

## References

1. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Proc. NeurIPS*, 2020.
2. G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods," in *Proc. ACM SIGIR*, 2009.
3. S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," *Found. Trends Inf. Retr.*, vol. 3, no. 4, pp. 333–389, 2009.
4. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in *Proc. EMNLP-IJCNLP*, 2019.
5. R. Nogueira and K. Cho, "Passage Re-ranking with BERT," *arXiv:1901.04085*, 2019.
6. Ollama, "Run large language models locally," https://ollama.com (accessed 2026).
7. Dayananda Sagar University, *MCA Handbook & Official Library Information*, referenced in `data/`.
