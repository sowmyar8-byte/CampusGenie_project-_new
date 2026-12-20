# CampusGenie — YouTube Demo Video Guide

> **Suggested Runtime:** 6:30 – 8:00 minutes  
> **Resolution / Format:** 1080p (1920×1080), 30 fps, screen share + clear voiceover (optional webcam PiP in corner)  
> **Demo Link Placeholder:** `[ADD_YOUTUBE_LINK_HERE]`  
> **Accuracy Note:** Do **not** read unverified benchmark numbers on camera. Run `python evaluate.py` first and paste your real output into Slide 5 before recording.

---

## Pre-Recording Checklist

- [ ] Virtual environment activated (`.venv\Scripts\Activate.ps1`)
- [ ] Ollama running with `llama3.2` and `gemma3:4b` pulled (verify via `ollama list`)
- [ ] Flask app started (`python app.py`) and accessible at `http://127.0.0.1:5000`
- [ ] `GET http://127.0.0.1:5000/health` returns JSON showing `index.exists: true` and `ollama_reachable: true`
- [ ] Browser tab zoomed to 110–125% for readability; test both dark & light themes
- [ ] Sample scanned PDF or `.txt` notice ready on Desktop to demonstrate live Knowledge Base upload
- [ ] Real `python evaluate.py` summary screenshot prepared (or explicitly show live `tests.json` demo + `TBD` note if recording before benchmark completion)
- [ ] Desktop notifications muted; no `.env` secrets or API keys visible on screen!

---

## Timestamped Shot-by-Shot Script & Narration

### Segment A — Title, Problem Statement & Objectives (`0:00 – 1:10`)

| Time | Visual / Screen Share | Key Narration Points |
|---|---|---|
| `0:00 – 0:20` | **Slide 1 (Title):** CampusGenie logo, tagline *"Privacy-Preserving Multilingual University Student Assistant"*, team names, department (DSU). | "Hello everyone! Today I'm presenting **CampusGenie**, an offline-first, AI-powered university student assistant built using grounded Retrieval-Augmented Generation." |
| `0:20 – 0:50` | **Slide 2 (Problem Statement):** Show collage of scattered PDFs / scanned circular (`25112026_16.pdf`) / generic chatbot hallucination example. | "Students regularly search across long academic handbooks and scanned circulars for rules like attendance thresholds, CIA/SEE weightage, or CGPA conversion. Generic cloud chatbots can hallucinate policies, expose institutional data, miss scanned circulars, and struggle with Kannada or Hindi queries." |
| `0:50 – 1:10` | **Slide 3 (Objectives):** Bullet list of 4 core goals: Grounded Citations, Offline Privacy, Multilingual Access, Live Document Management. | "Our objectives were clear: answer strictly from approved university documents with page citations, abstain safely when no document matches, run 100% locally via Ollama, support English, Kannada, and Hindi, and let admins update documents live." |

---

### Segment B — Proposed Methodology & Architecture (`1:10 – 2:30`)

| Time | Visual / Screen Share | Key Narration Points |
|---|---|---|
| `1:10 – 1:55` | **Slide 4 (Architecture Diagram):** Use the Mermaid diagram from `docs/PROJECT_REPORT.md` showing Ingestion (`pypdf` + optional OCR), Index (`chunks.json` + `embeddings.npy`), Hybrid Retrieval (Dense + BM25 + RRF + Cross-Encoder), Local LLM (Ollama), and Post-Processing. | "Here is the end-to-end architecture. First, `ingest.py` reads `.pdf`, `.txt`, and `.md` files—triggering optional OCR via `pypdfium2` and `rapidocr-onnxruntime` only when a PDF page has fewer than 25 non-whitespace characters. Documents are split into 160-word chunks with 25-word overlap and saved atomically." |
| `1:55 – 2:30` | Highlight the retrieval & safety branch on the diagram. | "When a student asks a question, we detect the language, rewrite multi-turn follow-ups, and translate Kannada or Hindi queries into English search queries. We then fuse dense cosine similarity and BM25 keyword scores using Reciprocal Rank Fusion, rerank the top 12 candidates with a Cross-Encoder, and apply strict abstention, repetition-loop, and confidence guards." |

---

### Segment C — Technologies, Tools & Models Used (`2:30 – 3:15`)

| Time | Visual / Screen Share | Key Narration Points |
|---|---|---|
| `2:30 – 3:15` | **Slide 5 (Tech Stack Table):** Backend (`Flask`, `python-dotenv`, `numpy`), Retrieval (`sentence-transformers`, custom BM25, `cross-encoder/ms-marco-MiniLM-L-6-v2`), LLMs (`Ollama`: `llama3.2`, `gemma3:4b`; optional Anthropic), OCR (`pypdf`, `pypdfium2`, `rapidocr-onnxruntime` / `easyocr`), Frontend (Vanilla HTML/CSS/JS, Web Speech API). | "CampusGenie is built on a lightweight Python/Flask stack with zero frontend build step. We use 384-dimensional normalized embeddings (`all-MiniLM-L6-v2` / `bge-small-en-v1.5`), a custom pure-Python BM25 scorer, MS-MARCO MiniLM Cross-Encoder reranking, and Ollama running `llama3.2` for English and `gemma3:4b` for Kannada and Hindi—with optional Anthropic API support via `.env`." |

---

### Segment D — Implementation & Live Working Demonstration (`3:15 – 5:45`)

| Time | Visual / Screen Share | Action & Narration |
|---|---|---|
| `3:15 – 3:40` | Terminal + Browser showing `GET /health` JSON. | Show `python app.py` running locally and open `/health` to prove the index is present (`8` files, `21` chunks), env configuration is valid, OCR status is visible, and Ollama is reachable. |
| `3:40 – 4:10` | CampusGenie Chat UI (English mode). | Ask: **"What attendance percentage do I need to write the end semester exam?"** Point out real-time SSE streaming, bold key numbers, green/amber confidence badge, source card with page number, and clickable follow-up chips. |
| `4:10 – 4:30` | Follow-up multi-turn query. | Click a follow-up chip or ask: **"What happens if I get an NE grade?"** Point out the `Understood as:` rewritten query chip proving conversational context handling. |
| `4:30 – 4:50` | Safe abstention (hallucination guard). | Ask an unanswerable question from `tests.json`: **"What is the campus Wi-Fi password?"** Highlight how CampusGenie cleanly refuses instead of guessing and suppresses source cards. |
| `4:50 – 5:15` | Multilingual Demo (`ಕನ್ನಡ` or `हिन्दी`). | Switch language picker to **Kannada** (`ಕನ್ನಡ`) or **Hindi** (`हिन्दी`). Ask about attendance or CGPA conversion. Show the `Understood as:` English translated search chip, native-script answer, localized follow-up chips, and optional TTS **Listen** button. |
| `5:15 – 5:45` | Knowledge Base Drawer + Theme + Calendar export. | Open **Knowledge Base**, show the 8 indexed files and chunk counts, demonstrate uploading a small test `.txt`/`.pdf` (or rejecting an empty PDF with a clean JSON error!), and note the **Google Calendar / `.ics` export** button when a date/deadline appears in an answer (such as from a circular notice). Toggle dark/light mode briefly. |

---

### Segment E — Results & Outcomes (`5:45 – 6:45`)

| Time | Visual / Screen Share | Key Narration Points |
|---|---|---|
| `5:45 – 6:45` | **Slide 6 (Evaluation Harness & Measured Results):** Show `tests.json` breakdown (32 queries: 27 answerable across 7 policy files, 5 unanswerable traps) and your **actual** `results.csv` summary output from `python evaluate.py`. | "To evaluate CampusGenie systematically, `evaluate.py` runs 32 curated test cases—27 answerable policy questions and 5 unanswerable traps—logging abstention accuracy, top-1 source accuracy, retrieval recall, and latency to `results.csv`, along with manual 1–5 rubric columns for relevance, factual consistency, and completeness." *(Read ONLY your real measured numbers from your run of `evaluate.py` here!)* |

---

### Segment F — Key Contributions, Limitations & Future Scope (`6:45 – 7:30`)

| Time | Visual / Screen Share | Key Narration Points |
|---|---|---|
| `6:45 – 7:30` | **Slide 7 (Contributions & Roadmap):** Summarize 3 contributions + 3 future items + GitHub repo link placeholder. | "To recap, CampusGenie delivers privacy-preserving local RAG, hybrid dense+BM25+reranker retrieval, multilingual Kannada/Hindi support with repetition guards, optional OCR fallback for scanned circulars, safe staged document uploads, and calendar deadline export. Next steps include incremental vector indexing, expanded multilingual benchmarks, and role-based admin access. Thank you for watching—links to the repository, report, research paper, and disclosure are in the description below!" |

---

## YouTube Description Template

```text
CampusGenie: Offline-First Multilingual University Student Assistant (Grounded Hybrid RAG)

In this demo, we walk through CampusGenie — a privacy-preserving university Q&A system built with Flask, SentenceTransformers, BM25 + Reciprocal Rank Fusion, Cross-Encoder Reranking, Ollama (llama3.2 & gemma3:4b), optional pure-Python OCR, and one-click RFC 5545 calendar exports.

Timestamps:
0:00 Problem Statement & Objectives
1:10 System Architecture & Methodology
2:30 Technologies, Tools & Models
3:15 Live Demo (Health Check, Q&A, Abstention, Multilingual, KB Drawer)
5:45 Evaluation Setup & Results
6:45 Key Contributions & Future Scope

Repository & Deliverables:
- GitHub: https://github.com/sowmyar8-byte/CampusGenie_project-_new
- Project Report: docs/PROJECT_REPORT.md
- Research Paper Draft: docs/RESEARCH_PAPER.md
- Invention Disclosure Draft: docs/PATENT_DISCLOSURE.md
```
