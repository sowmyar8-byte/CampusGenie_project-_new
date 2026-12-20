# CampusGenie 🎓

> **AI-Powered University Student Assistant using Grounded Hybrid Retrieval-Augmented Generation (RAG)**  
> Offline-First & Privacy-Preserving • Multilingual (EN, ಕನ್ನಡ, हिन्दी) • Dense + BM25 RRF Search • Cross-Encoder Reranking • Optional Pure-Python OCR • Calendar Deadlines

CampusGenie is a locally hosted conversational assistant for university students, faculty, and academic administrators. Students ask academic policy questions in plain natural language (attendance rules, condonation, CIA/SEE assessment, grading formulas, progression, curriculum, library info), and CampusGenie retrieves grounded passages from approved university documents (`.pdf`, `.txt`, `.md`). Answers include verifiable document titles and page numbers, and the assistant abstains when no supporting passage exists.

---

## 📚 Project Deliverables & Documentation

| Deliverable | Path / Link |
|---|---|
| **Project Report** | [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) |
| **Research Paper Draft (IEEE/ACM-style)** | [docs/RESEARCH_PAPER.md](docs/RESEARCH_PAPER.md) |
| **Invention Disclosure & Provisional Draft** | [docs/PATENT_DISCLOSURE.md](docs/PATENT_DISCLOSURE.md) |
| **YouTube Demo Video Guide & Script** | [docs/YOUTUBE_DEMO_GUIDE.md](docs/YOUTUBE_DEMO_GUIDE.md) |
| **Demo Video Link** | `[ADD_YOUTUBE_LINK_HERE]` |

---

## 🏗️ Architecture Overview

```mermaid
flowchart TD
    U["Browser UI (templates/index.html)"] -->|"SSE /ask_stream · REST API"| API["Flask Server (app.py)"]
    API --> RW["Language Detection, Rewrite & KN/HI -> EN Translation"]
    RW --> RET["Hybrid Retriever (Dense + BM25 + RRF k=60 + Cross-Encoder)"]
    IDX[("index/chunks.json & embeddings.npy")] --> RET
    ING["ingest.py (pypdf + optional pypdfium2/RapidOCR)"] --> IDX
    DATA[("data/*.pdf, *.txt, *.md")] --> ING
    RET -->|"Top-K passages + confidence"| GEN["Ollama (llama3.2 / gemma3:4b) or optional Anthropic"]
    GEN -->|"Abstention & repetition guards + follow-ups + deadlines"| U
```

### Core Capabilities
- **Hybrid Retrieval & Reranking:** Normalized 384-dim dense embeddings fused with custom BM25 (`k1=1.5`, `b=0.75`) via Reciprocal Rank Fusion (`k=60`, `CANDIDATES=12`), re-scored with `cross-encoder/ms-marco-MiniLM-L-6-v2` (`rerank_score >= -2.0`, `TOP_K=5`).
- **Grounded Abstention & Confidence Tiers:** First-sentence refusal detection (`REFUSAL_RE`), zero-evidence short-circuiting, and color-coded confidence badges (`high` / `medium` / `low`).
- **Optional Scanned PDF OCR Fallback:** Triggers only when `pypdf` extracts fewer than 25 non-whitespace characters per page, using `pypdfium2` (`scale=3.0`) + `rapidocr-onnxruntime` (or `easyocr`), capped at `OCR_MAX_PAGES=15`. Text-based PDFs, `.txt`, and `.md` files work cleanly even if OCR packages are omitted.
- **Multilingual Mode (`en`, `kn`, `hi`):** Unicode script detection, single-line English search-query translation with live `🔎 Understood as:` chip, native-script response prompts, repetition-loop interruption (`_has_repetition`), localized follow-up chips, and browser Web Speech API STT/TTS.
- **Live Knowledge Base Drawer:** Upload (up to 50 MB), list, delete, and hot-reload documents without restarting Flask. Uploads are validated in an isolated temporary directory with backup/restore rollback, atomic index replacement (`os.replace`), constant-time optional `ADMIN_TOKEN` checks (`hmac.compare_digest`), and thread-safe locks.
- **One-Click Calendar Export:** Regex deadline extraction (`extract_deadlines`) producing Google Calendar URLs and RFC 5545 `.ics` downloads (`GET /calendar.ics`) with a 24-hour reminder alarm.

---

## 🛠️ Setup & Installation (Windows PowerShell)

### 1. Use Python 3.12 or 3.11 (Recommended)
> **Important:** `rapidocr-onnxruntime` depends on `onnxruntime`, which does not publish Windows wheels for Python 3.15. Always create `.venv` with **Python 3.12** or **3.11**.

```powershell
# Check installed Python versions
py -0p

# Create virtual environment with Python 3.12
py -3.12 -m venv .venv

# Activate virtual environment
.venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Linux/macOS: `python3.12 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt`)*

**Optional OCR Fallback:** If you must run on a Python version without `onnxruntime` wheels, text-based `.pdf`, `.txt`, and `.md` files still work out of the box—just remove or skip `rapidocr-onnxruntime` during install. `ingest.py` guards OCR imports cleanly and reports `ocr_available` in `GET /health`.

### 2. Configure `.env`
If `.env` does not exist yet, copy the template:
```powershell
Copy-Item .env.example .env
```

Key settings:
```dotenv
LLM_PROVIDER=ollama
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
MULTILINGUAL_MODEL=gemma3:4b
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1

EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=5
MIN_SCORE=0.22
USE_HYBRID=true
USE_RERANKER=true
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
CANDIDATES=12

# Optional cloud fallback (only needed if LLM_PROVIDER=anthropic)
ANTHROPIC_API_KEY=

# Optional admin token for /upload, /reload, DELETE /documents/<name>
ADMIN_TOKEN=
OCR_MAX_PAGES=15
```

> **First-run cache note:** If `EMBED_MODEL` or `RERANK_MODEL` is not yet in your local Hugging Face cache (`~/.cache/huggingface/hub/`), temporarily set `HF_HUB_OFFLINE=0` and `TRANSFORMERS_OFFLINE=0` for the first download, then switch them back to `1`. Note that changing `EMBED_MODEL` requires rebuilding the index (`python ingest.py`).

### 3. Pull Local LLMs via Ollama
Ensure [Ollama](https://ollama.com) is installed and running:
```powershell
ollama pull llama3.2
ollama pull gemma3:4b
```

---

## 🏃 Running the Application

```powershell
# Activate .venv (if not already active)
.venv\Scripts\Activate.ps1

# (Optional / after changing files in data/) Rebuild the index
python ingest.py

# Start the Flask web server
python app.py
```

- Web UI: **`http://127.0.0.1:5000`**
- Health check: **`http://127.0.0.1:5000/health`** (reports index status, env validation warnings, `ocr_available`, active models, and Ollama connectivity)

---

## 📊 Evaluation & Benchmark Status

Run the 32-question benchmark suite (`tests.json`: **27 answerable** across 7 policy documents + **5 unanswerable** out-of-scope traps):

```powershell
python evaluate.py
```

This writes `results.csv` with automated retrieval/abstention/latency fields plus three manual scoring columns (`relevance_1to5`, `factual_consistency_1to5`, `completeness_1to5`).

> **Verified Snapshot Note:** `results.csv` is not currently committed in this repository. All unmeasured benchmark metrics are marked `TBD` until you run `python evaluate.py` locally.

| Metric | Current Value |
|---|:---:|
| Active documents in `data/` | 8 files (`1` PDF + `7` TXT) |
| Indexed chunks / embedding shape | 21 chunks / `(21, 384)` `float32` |
| Benchmark questions (`tests.json`) | 32 (27 answerable, 5 unanswerable) |
| Answerable questions answered | `TBD` |
| Top-1 source accuracy | `TBD` |
| Source among retrieved (recall) | `TBD` |
| Unanswerable questions refused | `TBD` |
| Median latency (s) | `TBD` |

---

## 📡 REST API Reference

| Method | Endpoint | Description | Admin Token |
|---|---|---|:---:|
| `GET` | `/` | Single-page chat UI, dark/light theme, STT/TTS, KB drawer | No |
| `POST` | `/ask` | Synchronous JSON Q&A (used by `evaluate.py`) | No |
| `POST` | `/ask_stream` | Real-time SSE streaming (`token`, `rewrite`, `done`, `error`) | No |
| `POST` | `/feedback` | Log thumbs up/down feedback to `feedback.jsonl` | No |
| `GET` | `/health` | Index status, env validation, OCR flag, models, Ollama reachability | No |
| `GET` | `/documents` | List indexed documents with chunk counts and sizes | No |
| `POST` | `/upload` | Stage, validate, index, and hot-reload `.pdf`/`.txt`/`.md` (max 50 MB) | If `ADMIN_TOKEN` set |
| `DELETE` | `/documents/<filename>` | Delete document and rebuild index atomically | If `ADMIN_TOKEN` set |
| `POST` | `/reload` | Hot-reload index files into memory | If `ADMIN_TOKEN` set |
| `GET` | `/calendar.ics` | Download RFC 5545 `.ics` event with 24-hour `VALARM` reminder | No |

---

## 📁 Repository Structure

```text
campusgenie/
├── app.py                  # Flask server, SSE streaming, staged uploads, health & calendar API
├── rag.py                  # Hybrid retrieval (dense+BM25+RRF), reranker, Ollama/Anthropic, guards
├── ingest.py               # PDF/TXT/MD parsing, optional OCR fallback, chunking, atomic indexing
├── evaluate.py             # Evaluation harness: tests.json -> results.csv
├── tests.json              # 32 benchmark queries (27 answerable + 5 unanswerable)
├── requirements.txt        # Python dependencies
├── .env.example            # Annotated environment template (safe to commit)
├── .gitignore              # Excludes .env, .venv/, venv/, __pycache__/, temp uploads, index bins
├── docs/
│   ├── PROJECT_REPORT.md       # Complete project report
│   ├── RESEARCH_PAPER.md       # IEEE/ACM-style draft paper
│   ├── PATENT_DISCLOSURE.md    # Invention disclosure & provisional draft
│   └── YOUTUBE_DEMO_GUIDE.md   # Timestamped demo script & checklist
├── data/                   # Approved institutional documents (8 files)
├── data_sample/            # Sample institutional documents
├── index/                  # Local generated index (git-ignored)
└── templates/
    └── index.html          # Single-page responsive UI
```

---

## 🔒 Security & Repository Hygiene

- `.gitignore` excludes `.env`, `.venv/`, `venv/`, `__pycache__/`, temporary upload directories (`tmp_uploads/`, `data/.tmp_uploads/`, `uploads/`), generated index binaries (`index/*.npy`, `index/*.json`), `*.log`, and `feedback.jsonl`.
- Never commit API keys, `.env`, or `.venv/`.
- Set `ADMIN_TOKEN` in `.env` before exposing the app beyond `127.0.0.1`.
- **IP Timing Note:** If you plan to seek patent protection based on [docs/PATENT_DISCLOSURE.md](docs/PATENT_DISCLOSURE.md), consult your university's IPR cell or a patent attorney **before** making the GitHub repository or YouTube demo public.

---

## 📄 License

MIT License. Developed for Dayananda Sagar University (DSU) students and academic departments.
