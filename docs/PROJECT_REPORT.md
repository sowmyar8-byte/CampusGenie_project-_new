# CampusGenie: Project Report

> **Project Title:** CampusGenie — Privacy-Preserving Multilingual University Student Assistant Using Grounded Hybrid Retrieval-Augmented Generation  
> **Target Institution:** Dayananda Sagar University (DSU), Bengaluru  
> **Repository Root:** `campusgenie/`  
> **Report Status:** Draft grounded in verified repository implementation; live benchmark metrics marked `TBD` pending `python evaluate.py` execution.

---

## 1. Abstract

CampusGenie is a locally hosted, privacy-preserving Retrieval-Augmented Generation (RAG) web assistant built for university students, faculty, and academic administrators. Instead of relying on cloud-hosted AI services or ungrounded LLM responses, CampusGenie retrieves relevant passages from approved institutional documents (`.pdf`, `.txt`, and `.md`) using a hybrid Dense Vector + BM25 Reciprocal Rank Fusion (RRF) pipeline refined by a second-stage Cross-Encoder reranker. Responses are generated using local Large Language Models served via Ollama (`llama3.2` for English and `gemma3:4b` for Kannada and Hindi), with an optional Anthropic API provider controlled by environment configuration.

The system incorporates optional page-level OCR fallback (`pypdfium2` + `rapidocr-onnxruntime` or `easyocr`) for scanned circulars, strict grounded abstention guardrails to minimize hallucinations, confidence badges, page-level source citations, multilingual query translation and localized follow-up suggestions, browser-based speech input/output, one-click calendar deadline exports (Google Calendar URLs and RFC 5545 `.ics` files with a 24-hour reminder alarm), and a live Knowledge Base management drawer with atomic index updates and rollback protection.

---

## 2. Problem Statement

University students routinely need accurate, timely answers regarding academic regulations—attendance thresholds, condonation approvals, Continuous Internal Assessment (CIA) and Semester End Examination (SEE) weightages, grading formulas, progression criteria, curriculum details, library services, and campus contacts. In practice, these policies are dispersed across lengthy PDF handbooks, text notices, and scanned physical circulars:

1. **Fragmented information access:** Students spend unnecessary time searching static PDFs or queuing at administrative offices for routine policy queries.
2. **Hallucination risk in generic chatbots:** Off-the-shelf LLMs frequently invent academic rules, percentages, or dates when they lack institutional grounding.
3. **Privacy & cost constraints:** Sending student queries or institutional drafts to external cloud APIs creates recurring costs and data governance concerns.
4. **Scanned document blind spots:** Standard PDF text extractors fail on image-only scanned circulars.
5. **Language accessibility:** Non-English-first students often prefer asking questions in regional languages such as Kannada (`ಕನ್ನಡ`) or Hindi (`हिन्दी`), yet most official handbooks are published only in English.

---

## 3. Objectives

1. **Grounded question answering:** Answer student queries strictly from approved institutional documents with verifiable document titles and PDF page citations.
2. **Safe abstention:** Detect insufficient retrieval evidence or model refusal signals and abstain cleanly instead of fabricating policies.
3. **Hybrid semantic + lexical retrieval:** Combine dense vector search with BM25 keyword matching via RRF and Cross-Encoder reranking to handle both natural-language phrasing and exact academic acronyms (`NE`, `CIA`, `SEE`, `CGPA`, `DSU`).
4. **Offline-first privacy:** Execute embeddings, reranking, optional OCR, and LLM inference locally via Hugging Face SentenceTransformers and Ollama.
5. **Multilingual accessibility:** Support English, Kannada, and Hindi queries and responses through script detection, English search-query translation, repetition-loop protection, localized follow-ups, and browser STT/TTS.
6. **Maintainable knowledge base:** Allow administrators to upload, validate, index, reload, and delete documents live via a web UI drawer without restarting the server.
7. **Actionable outputs:** Automatically extract concrete dates/deadlines from answers and export them as Google Calendar links or RFC 5545 `.ics` files.

---

## 4. System Architecture

```mermaid
flowchart TD
    U["Student / Admin Browser (templates/index.html)"] -->|"POST /ask_stream (SSE)"| API["Flask Server (app.py)"]
    U -->|"GET/POST/DELETE /documents, /upload, /reload"| API
    U -->|"GET /calendar.ics"| API
    U -->|"POST /feedback"| API
    U -->|"GET /health"| API

    API --> RW["Query Rewriter & Language Detector (rag.py)"]
    RW -->|"KN / HI query"| TR["English Search Query Translator"]
    TR --> RET["Hybrid Retriever"]
    RW -->|"EN query"| RET

    subgraph RET ["Hybrid Retrieval & Reranking (rag.py)"]
        DENSE["Dense Cosine Search (384-dim vectors)"]
        BM25["BM25 Sparse Search (k1=1.5, b=0.75)"]
        RRF["Reciprocal Rank Fusion (k=60)"]
        CE["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
        DENSE --> RRF
        BM25 --> RRF
        RRF --> CE
    end

    IDX[("Local Index: index/chunks.json & embeddings.npy")] --> DENSE
    IDX --> BM25

    ING["Document Ingestion (ingest.py)"] -->|"pypdf + optional OCR (pypdfium2 + RapidOCR/EasyOCR)"| IDX
    DATA[("Approved Docs: data/*.pdf, *.txt, *.md")] --> ING

    CE -->|"Top-K passages + confidence"| GEN["LLM Generator (Ollama llama3.2 / gemma3:4b or optional Anthropic)"]
    GEN -->|"Abstention & repetition guard"| POST["Post-Processing: Sources, Follow-ups, Deadlines"]
    POST -->|"SSE token / rewrite / done"| U
```

---

## 5. Module Breakdown

| File / Path | Responsibility | Key Components & Details |
|---|---|---|
| `app.py` | Flask web backend & REST API | Routes: `/`, `/ask`, `/ask_stream`, `/feedback`, `/health`, `/reload`, `/documents`, `/upload`, `/documents/<filename>`, `/calendar.ics`, `/favicon.ico`. Thread locks (`_index_lock`, `_feedback_lock`), constant-time `ADMIN_TOKEN` validation (`hmac.compare_digest`), temp-staged upload validation with backup/restore rollback, JSON error handlers (`404`, `413`, `500`, `503`). |
| `rag.py` | Core RAG & LLM orchestration | Lazy-loaded `SentenceTransformer` embedder, `CrossEncoder` reranker, and optional `anthropic` client; BM25 index; RRF fusion; LRU query embedding cache (`maxsize=128`); Ollama model resolution with 60 s refresh TTL; Kannada/Hindi detection & translation; repetition-loop guard; refusal detection (`REFUSAL_RE`); confidence tiers; localized follow-up pools; regex deadline extraction (`extract_deadlines`); `validate_env()`. |
| `ingest.py` | Document parsing, chunking & indexing | Reads `.pdf`, `.txt`, `.md` from `DATA_DIR`; parses optional `TITLE:` / `SOURCE:` headers; detects encrypted PDFs; optional lazy-loaded page-level OCR fallback (`is_ocr_available()`, `OCR_MAX_PAGES=15`, `scale=3.0`); paragraph/sentence/sliding-window chunking (`MAX_WORDS=160`, `OVERLAP=25`); atomic index persistence via `os.replace()`. |
| `evaluate.py` | Automated benchmark runner | Executes `tests.json` through `rag.answer()`, records abstention correctness, top-1 source accuracy, retrieval recall, latency, and blank human-rating columns (`relevance_1to5`, `factual_consistency_1to5`, `completeness_1to5`) to `results.csv`. |
| `templates/index.html` | Single-page web UI | Responsive chat interface, dark/light theme, SSE streaming consumer, `Understood as:` rewrite chip, confidence badges, source cards, clickable follow-up chips, calendar export buttons, language switcher (`en`/`kn`/`hi`), browser Web Speech API STT/TTS, Knowledge Base drawer with drag-and-drop upload. |
| `tests.json` | Evaluation dataset | 32 questions: 27 answerable queries mapped to 7 expected source documents, plus 5 unanswerable out-of-scope traps (`expected_source: null`). |
| `data/` | Active knowledge base corpus | 8 institutional files (`25112026_16.pdf` + 7 `dsu_*.txt` files). |
| `index/` | Generated search index | `chunks.json` (21 chunks) and `embeddings.npy` (float32 matrix, shape `21 × 384`). |

---

## 6. Technology Stack & Models

| Layer | Technology / Model | Notes (from repository config & code) |
|---|---|---|
| Backend Framework | Flask (`>=3.0`), `werkzeug` | WSGI dev server defaults to `127.0.0.1:5000` (`HOST`, `PORT`) |
| Env Management | `python-dotenv` (`>=1.0`) | Loads `.env`; validated via `rag.validate_env()` |
| Vector Math & Storage | NumPy (`>=1.26`), JSON | Normalized `float32` matrix saved in `index/embeddings.npy` |
| Dense Embeddings | `sentence-transformers` (`>=3.0`) | `.env` / `.env.example`: `sentence-transformers/all-MiniLM-L6-v2` (384-dim); code fallback default: `BAAI/bge-small-en-v1.5` (384-dim) |
| Sparse Retrieval | Custom BM25 (`rag.py`) | Pure Python `Counter`-based BM25 (`k1=1.5`, `b=0.75`) |
| Second-Stage Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Controlled by `USE_RERANKER=true`, `CANDIDATES=12`, threshold `>= -2.0` |
| Local LLM Inference | Ollama (`requests>=2.31`) | `llama3.2` (English), `gemma3:4b` (Kannada & Hindi) via `/api/chat` |
| Optional Cloud LLM | Anthropic SDK (`anthropic>=0.40`) | Only active when `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` is set |
| PDF Parsing | `pypdf` (`>=4.0`) | Extracts per-page text and checks encryption |
| Optional OCR | `pypdfium2` (`>=4.0`), `rapidocr-onnxruntime` (`>=1.2`) or `easyocr` | Guarded optional dependency; triggers only when extracted text `< 25` non-whitespace chars |
| Frontend | HTML5, CSS3, Vanilla JS | No frontend build step; Web Speech API for voice STT/TTS |

---

## 7. Implementation Details

### 7.1 Verified Knowledge Base Snapshot

| File | Indexed Chunks |
|---|---:|
| `25112026_16.pdf` | 2 |
| `dsu_code_of_conduct.txt` | 2 |
| `dsu_library_and_contacts.txt` | 2 |
| `dsu_mca_admission_eligibility.txt` | 2 |
| `dsu_mca_assessment_exams.txt` | 4 |
| `dsu_mca_attendance_rules.txt` | 3 |
| `dsu_mca_curriculum.txt` | 3 |
| `dsu_mca_registration_progression.txt` | 3 |
| **Total** | **21 chunks (384-dim `float32`)** |

### 7.2 Retrieval, Thresholding & Confidence Scoring
- Query embedding uses an LRU cache (`maxsize=128`) and applies the BGE retrieval prefix only when `"bge"` appears in `EMBED_MODEL`.
- Hybrid retrieval fuses top `CANDIDATES=12` dense hits and positive-scoring BM25 hits using Reciprocal Rank Fusion (`1 / (60 + rank)`).
- Passages are kept if dense cosine similarity `>= MIN_SCORE` (`0.22`) or if they rank in the top 3 BM25 keyword results.
- Cross-Encoder reranking keeps passages with `rerank_score >= -2.0` and returns up to `TOP_K=5`.
- Confidence badges map `rerank_score` to `high` (`>= 1.0`), `medium` (`>= -0.5`), or `low` (`>= -2.0`), falling back to cosine similarity thresholds (`0.55` / `0.38` / `MIN_SCORE`) when reranking is disabled.

### 7.3 Grounding, Abstention & Multilingual Guards
- `SYSTEM_PROMPT` restricts the model to provided context passages, limits length to under 120 words, and mandates the exact English refusal phrase when ungrounded.
- `_abstained()` inspects only the first sentence using `REFUSAL_RE` so legitimate answers containing phrases like "not specified" later in the response are not falsely discarded.
- For Kannada and Hindi, `_has_repetition()` detects degenerate tail loops (1–6 character substrings repeated 4 times consecutively) and falls back cleanly to the localized abstention message.
- `extract_deadlines()` uses four regular expression patterns (day-month-year words, month-day-year words, ISO `YYYY-MM-DD`, numeric `DD/MM/YYYY`) to emit up to 3 calendar entries with Google Calendar URLs and `/calendar.ics` export support.

### 7.4 Reliability, Security & Code Audit Improvements
- Anchored all filesystem paths (`DATA_DIR`, `INDEX_DIR`, `FEEDBACK_PATH`, `tests.json`, `results.csv`) to `BASE_DIR = Path(__file__).resolve().parent` with optional env overrides.
- Fixed an upload overwrite bug in `POST /upload` by staging uploads inside a temporary directory and backing up existing files before atomic replacement and index rebuild.
- Added atomic index file replacement (`os.replace`) in `ingest.py` and rejected empty/zero-chunk builds.
- Added optional OCR availability checks (`ingest.is_ocr_available()`) with descriptive warning logs and HTTP error responses instead of silent exception swallowing.
- Added `rag.validate_env()` checks for `LLM_PROVIDER` and `ANTHROPIC_API_KEY`, surfaced in startup logs and `GET /health`.
- Replaced string equality in `check_admin()` with `hmac.compare_digest()`.
- Added thread-local snapshot references in `rag.retrieve()` and 60 s refresh / empty-list re-fetch in `_get_available_ollama_models()`.

---

## 8. Evaluation & Test Plan

The evaluation harness (`evaluate.py`) runs the 32 test cases in `tests.json` (27 answerable questions across 7 policy documents and 5 unanswerable out-of-scope traps).

> **Note:** `results.csv` is not currently present in this repository snapshot. Therefore, all live evaluation metrics below are marked `TBD` until `python evaluate.py` is run against a live Ollama instance.

| Metric | Value | Source |
|---|---:|---|
| Total benchmark questions | 32 | Verified (`tests.json`) |
| Answerable / Unanswerable split | 27 / 5 | Verified (`tests.json`) |
| Indexed documents / chunks / dims | 8 / 21 / 384 | Verified (`index/`) |
| Answerable questions answered | `TBD` | Run `python evaluate.py` |
| Top-1 source accuracy | `TBD` | Run `python evaluate.py` |
| Source in retrieved top-K (recall) | `TBD` | Run `python evaluate.py` |
| Unanswerable correctly refused | `TBD` | Run `python evaluate.py` |
| Median end-to-end latency | `TBD` | Run `python evaluate.py` |
| Mean human relevance (1–5) | `TBD` | Manual column in `results.csv` |
| Mean factual consistency (1–5) | `TBD` | Manual column in `results.csv` |
| Mean completeness (1–5) | `TBD` | Manual column in `results.csv` |

---

## 9. Limitations

1. **Small corpus & flat-file index:** Storing vectors in a NumPy array and JSON works well for small-to-medium university handbooks, but does not provide incremental per-document vector updates (uploading or deleting a file rebuilds the full index).
2. **Regex-based deadline extraction:** `extract_deadlines()` matches only explicit years `2020–2029` (`202\d`) and cannot resolve relative phrases (e.g., "next Friday" or "within 7 days").
3. **Optional OCR wheel compatibility:** `rapidocr-onnxruntime` depends on `onnxruntime`, which requires a compatible Python version on Windows (Python 3.11/3.12 recommended; Python 3.15 has no wheel).
4. **No automated CI unit tests yet:** The repo relies on `tests.json` + `evaluate.py` (end-to-end LLM evaluation) and manual API verification rather than mocked unit tests.
5. **Single-process locking:** Thread locks protect concurrent requests within one Flask worker, not multi-worker Gunicorn/uWSGI deployments.
6. **Embedding model consistency:** `.env` specifies `sentence-transformers/all-MiniLM-L6-v2` while `rag.py`'s fallback default is `BAAI/bge-small-en-v1.5`; both are 384-dim, so `index/` must always be rebuilt after changing `EMBED_MODEL`.

---

## 10. Future Scope

- Migrate vector storage to incremental indexing (e.g., FAISS, ChromaDB, or SQLite-vec) to eliminate full rebuilds on document upload.
- Add automated mocked pytest suites for retrieval, upload validation, calendar export, and refusal detection.
- Expand evaluation benchmarks to Kannada and Hindi queries (`tests_kn.json`, `tests_hi.json`) with verified native-speaker scoring.
- Add role-based authentication (student vs. faculty vs. admin) and audit logging for knowledge base mutations.
- Integrate table-aware PDF parsing and automated circular scrapers for approved campus web portals.
- Extend `extract_deadlines()` beyond `202\d` years and support event time ranges / timezone metadata.

---

## 11. References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020.
2. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR 2009.
3. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval.
4. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.
5. Nogueira, R., & Cho, K. (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
6. Ollama Documentation: https://ollama.com
7. Dayananda Sagar University Official Library & MCA Handbook sources referenced in `data/*.txt`.
