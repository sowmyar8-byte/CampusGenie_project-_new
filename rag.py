"""CampusGenie RAG core: hybrid retrieval (dense + BM25), query rewriting, streaming generation."""
import datetime
import functools
import json
import logging
import math
import os
import re
import threading
import time
import urllib.parse
from collections import Counter
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve_dir(env_name: str, default_name: str) -> Path:
    raw = (os.getenv(env_name) or "").strip()
    if not raw:
        return BASE_DIR / default_name
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p)


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %s", name, raw, default)
        return default


DATA_DIR = _resolve_dir("DATA_DIR", "data")
INDEX_DIR = _resolve_dir("INDEX_DIR", "index")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5").strip() or "BAAI/bge-small-en-v1.5"
TOP_K = max(1, _env_int("TOP_K", 5))
MIN_SCORE = _env_float("MIN_SCORE", 0.22)
PROVIDER = (os.getenv("LLM_PROVIDER", "ollama") or "ollama").strip().lower()
USE_HYBRID = (os.getenv("USE_HYBRID", "true") or "true").strip().lower() in ("true", "1", "yes")
USE_RERANKER = (os.getenv("USE_RERANKER", "true") or "true").strip().lower() in ("true", "1", "yes")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip() or "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = max(TOP_K, _env_int("CANDIDATES", 12))
SUPPORTED_PROVIDERS = {"ollama", "anthropic"}
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def validate_env() -> dict:
    """Validate runtime environment configuration without exposing secret values."""
    warnings = []
    provider = (os.getenv("LLM_PROVIDER", "ollama") or "ollama").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        warnings.append(
            f"Unsupported LLM_PROVIDER='{provider}'. Expected one of: {sorted(SUPPORTED_PROVIDERS)}. Falling back to 'ollama'."
        )
    if provider == "anthropic":
        api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if not api_key:
            warnings.append(
                "LLM_PROVIDER='anthropic' requires ANTHROPIC_API_KEY to be set in .env or environment."
            )
    return {
        "valid": len(warnings) == 0,
        "provider": provider,
        "anthropic_key_configured": bool((os.getenv("ANTHROPIC_API_KEY") or "").strip()),
        "warnings": warnings,
    }


def get_query_prefix() -> str:
    """Only apply prefix when model name contains 'bge' to avoid degrading other models."""
    return QUERY_PREFIX if "bge" in EMBED_MODEL.lower() else ""

FALLBACK = ("I can't confirm this from the university documents I have. "
            "Please contact the relevant university office or check the official notice.")

FALLBACK_BY_LANG = {
    "en": (
        "I can't confirm this from the university documents I have. "
        "Please contact the relevant university office or check the official notice."
    ),
    "kn": (
        "ನನ್ನಲ್ಲಿರುವ ವಿಶ್ವವಿದ್ಯಾಲಯದ ದಾಖಲೆಗಳಿಂದ ಇದನ್ನು ದೃಢೀಕರಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ. "
        "ದಯವಿಟ್ಟು ಸಂಬಂಧಿತ ವಿಶ್ವವಿದ್ಯಾಲಯದ ಕಚೇರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ ಅಥವಾ ಅಧಿಕೃತ ಪ್ರಕಟಣೆಯನ್ನು ಪರಿಶೀಲಿಸಿ."
    ),
    "hi": (
        "मेरे पास उपलब्ध विश्वविद्यालय के दस्तावेज़ों से मैं इसकी पुष्टि नहीं कर सकता। "
        "कृपया संबंधित विश्वविद्यालय कार्यालय से संपर्क करें या आधिकारिक सूचना देखें।"
    ),
}

LANG_PROMPT_ADDITIONS = {
    "kn": (
        "\n\nIMPORTANT LANGUAGE INSTRUCTION:\n"
        "You must write your final answer in natural, fluent Kannada (ಕನ್ನಡ). "
        "Write 100% in clear, natural Kannada script (ಕನ್ನಡ) without stray English or foreign words "
        "(for example, always write 'ಅನುಮತಿ' rather than 'permiso'), while keeping numbers, dates, and "
        "official acronyms like DSU, MCA, CGPA, and NE clear. "
        "CRITICAL: If the context passages do not contain the answer, you must output EXACTLY the English phrase: "
        "'I can't confirm this from the university documents I have.' and nothing else."
    ),
    "hi": (
        "\n\nIMPORTANT LANGUAGE INSTRUCTION:\n"
        "You must write your final answer in natural, fluent Hindi (हिन्दी). "
        "Keep technical terms, numbers, dates, and official acronyms (e.g. DSU, MCA, CGPA, NE, ERP, UTR) clear. "
        "CRITICAL: If the context passages do not contain the answer, you must output EXACTLY the English phrase: "
        "'I can't confirm this from the university documents I have.' and nothing else."
    ),
}

TRANSLATE_TO_ENGLISH_PROMPT = (
    "Translate the user's question into a single concise English search query for university academic rules. "
    "Output ONLY the English question on one line—no greetings, explanations, quotes, or bullet points."
)


def detect_lang(text: str) -> str:
    """Detect if text contains Kannada or Devanagari (Hindi) characters."""
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "kn"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    return "en"

SYSTEM_PROMPT = (
    "You are CampusGenie, a friendly assistant for Dayananda Sagar University students. "
    "Answer ONLY from the context passages provided. If they do not contain the answer, "
    "reply exactly: I can't confirm this from the university documents I have. "
    "Never invent rules, numbers, dates or fees.\n"
    "Style: start with the direct answer in one sentence, then add short supporting "
    "details. Use plain, simple language. Use a short bullet list (lines starting with '- ') "
    "when there are several items or steps. Bold only key numbers or terms with **double asterisks**. "
    "Do NOT mention passage numbers, file names, page numbers or phrases like 'according to the context'. "
    "Use ONLY facts written in the passages: do not add examples, background or extra explanations, and do not mix facts from different rules. For grades, marks or numbers, read the value directly from the passage line. "
    "Keep it under 120 words. If the passages mention a caveat (for example rules differ by programme "
    "or year), include it in one short closing sentence."
)

REWRITE_PROMPT = (
    "Rewrite the student's latest message as ONE standalone question that makes sense without the "
    "conversation. Keep all names, numbers and technical terms. If it is already standalone, repeat it "
    "unchanged. Output ONLY the question, nothing else."
)

# ---------------------------------------------------------------- keyword search (BM25)
STOP = set("a an the is are was were of to in on for and or what how do does can i my me we it that "
           "this with be at by as if from when which who will should".split())


def tok(t):
    return [w for w in re.findall(r"[a-z0-9+]+", t.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(tok(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.docs]
        self.avg = max(sum(self.len) / max(len(self.len), 1), 1.0)
        n = len(docs)
        df = Counter()
        for c in self.docs:
            df.update(c.keys())
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q, out = tok(query), np.zeros(len(self.docs))
        avg = max(self.avg, 1.0)
        for i, c in enumerate(self.docs):
            for w in q:
                if w in c:
                    f = c[w]
                    out[i] += self.idf[w] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / avg))
        return out


# ---------------------------------------------------------------- loading
_init_lock = threading.Lock()
_embedder = _reranker = _chunks = _vectors = _bm25 = None
_session = requests.Session()
_anthropic_client = None


def _get_anthropic_client():
    global _anthropic_client
    api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to .env or switch LLM_PROVIDER=ollama."
        )
    if _anthropic_client is None:
        with _init_lock:
            if _anthropic_client is None:
                import anthropic
                _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


def _load_embedder():
    global _embedder
    if _embedder is None:
        with _init_lock:
            if _embedder is None:
                from sentence_transformers import SentenceTransformer
                _embedder = SentenceTransformer(EMBED_MODEL)


def _load_reranker():
    global _reranker
    if _reranker is None:
        with _init_lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder
                _reranker = CrossEncoder(RERANK_MODEL)


def _load_index():
    global _chunks, _vectors, _bm25
    if _chunks is None:
        with _init_lock:
            if _chunks is None:
                if not (INDEX_DIR / "chunks.json").exists():
                    raise RuntimeError("Index not found. Run: python ingest.py")
                _chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
                _vectors = np.load(INDEX_DIR / "embeddings.npy")
                _bm25 = BM25([c.get("title", "") + " " + c["text"] for c in _chunks])


def reload_index():
    """Thread-safe reload of index files from disk."""
    global _chunks, _vectors, _bm25
    with _init_lock:
        chunks_path = INDEX_DIR / "chunks.json"
        vec_path = INDEX_DIR / "embeddings.npy"
        if not chunks_path.exists() or not vec_path.exists():
            raise RuntimeError("Index not found. Run: python ingest.py")
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        vectors = np.load(vec_path)
        bm25 = BM25([c.get("title", "") + " " + c["text"] for c in chunks])
        _chunks = chunks
        _vectors = vectors
        _bm25 = bm25
        embed_query.cache_clear()
    return {"chunks": len(_chunks), "dim": int(_vectors.shape[1]) if _vectors is not None else 0}


def warmup():
    """Preload models and index into memory to avoid latency on first request."""
    _load_embedder()
    _load_index()
    if USE_RERANKER:
        _load_reranker()
    embed_query("warmup question")
    return {"status": "ready", "embed_model": EMBED_MODEL, "provider": PROVIDER}


def embed(texts):
    _load_embedder()
    return _embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)


@functools.lru_cache(maxsize=128)
def embed_query(query: str) -> np.ndarray:
    """Cached query embedding with model-specific prefix applied only when needed."""
    prefix = get_query_prefix()
    return embed([prefix + query])[0]


# ---------------------------------------------------------------- retrieval
def rerank(question, passages, k, min_rerank_score=-2.0):
    _load_reranker()
    scores = _reranker.predict([(question, p["text"]) for p in passages])
    for p, sc in zip(passages, scores):
        p["rerank_score"] = float(sc)
    reranked = [p for p in passages if p["rerank_score"] >= min_rerank_score]
    return sorted(reranked, key=lambda p: -p["rerank_score"])[:k]


def retrieve(question, k=TOP_K, min_score=MIN_SCORE):
    """Dense search, optionally fused with BM25 (reciprocal rank fusion), optionally reranked.
    The semantic score threshold always decides whether a passage is trusted."""
    _load_index()
    with _init_lock:
        chunks = _chunks
        vectors = _vectors
        bm25 = _bm25
    if not chunks or vectors is None or len(chunks) == 0:
        return []
    dense = vectors @ embed_query(question)
    pool = max(CANDIDATES, k) if (USE_HYBRID or USE_RERANKER) else k
    dense_rank = list(np.argsort(-dense)[:pool])
    top3_kw = set()
    if USE_HYBRID and bm25 is not None:
        bs = bm25.scores(question)
        kw_rank = [i for i in np.argsort(-bs)[:pool] if bs[i] > 0]
        top3_kw = set(kw_rank[:3])
        fused = {}
        for r, i in enumerate(dense_rank):
            fused[i] = fused.get(i, 0) + 1 / (60 + r)
        for r, i in enumerate(kw_rank):
            fused[i] = fused.get(i, 0) + 1 / (60 + r)
        order = sorted(fused, key=lambda i: -fused[i])
    else:
        order = dense_rank

    found = [
        dict(chunks[i], score=float(dense[i]))
        for i in order
        if (dense[i] >= min_score or (USE_HYBRID and i in top3_kw))
    ]
    if USE_RERANKER and found:
        found = rerank(question, found[:pool], k)
    return found[:k]


# ---------------------------------------------------------------- LLM calls
_available_ollama_models = None
_models_fetched_at = 0.0
_models_lock = threading.Lock()


def _get_available_ollama_models() -> list[str]:
    global _available_ollama_models, _models_fetched_at
    now = time.monotonic()
    # Refresh if never fetched, previously empty, or older than 60s
    if _available_ollama_models is None or not _available_ollama_models or (now - _models_fetched_at) > 60.0:
        with _models_lock:
            now = time.monotonic()
            if _available_ollama_models is None or not _available_ollama_models or (now - _models_fetched_at) > 60.0:
                try:
                    url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
                    r = _session.get(f"{url}/api/tags", timeout=3.0)
                    if r.status_code == 200:
                        _available_ollama_models = [m.get("name", "") for m in r.json().get("models", [])]
                        _models_fetched_at = now
                    else:
                        _available_ollama_models = []
                        _models_fetched_at = now
                except Exception:
                    _available_ollama_models = []
                    _models_fetched_at = now
    return _available_ollama_models or []


def _resolve_ollama_model(target: str, default: str) -> str:
    models = _get_available_ollama_models()
    if not models:
        return target
    if target in models:
        return target
    if f"{target}:latest" in models:
        return f"{target}:latest"
    if target.endswith(":latest") and target[:-7] in models:
        return target[:-7]
    for m in models:
        if m.startswith(target) or target.startswith(m.split(":")[0]):
            return m
    return default


def _get_ollama_model(lang="en") -> str:
    """Return model for generation. Defaults to gemma3:4b for Kannada/Hindi if available, else OLLAMA_MODEL."""
    default_env = os.getenv("OLLAMA_MODEL", "llama3.2")
    default_resolved = _resolve_ollama_model(default_env, default_env)
    if lang != "en":
        target = os.getenv("MULTILINGUAL_MODEL", "gemma3:4b")
        selected = _resolve_ollama_model(target, default_resolved)
    else:
        selected = default_resolved
    print(f"[CampusGenie] Selected Ollama model for lang='{lang}': '{selected}'")
    return selected


def _handle_ollama_error(e: Exception):
    """Raise clean user-facing error when local Ollama service is unreachable."""
    msg = str(e).lower()
    if isinstance(e, requests.exceptions.ConnectionError) or "connection refused" in msg or "connectionpool" in msg or "max retries exceeded" in msg:
        raise RuntimeError("Local Ollama service is not running. Start Ollama and retry.") from e


def complete(system, user, max_tokens=500, model=None, lang="en"):
    if PROVIDER == "anthropic":
        client = _get_anthropic_client()
        m = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        msg = client.messages.create(
            model=m, max_tokens=max_tokens,
            temperature=0.2, system=system, messages=[{"role": "user", "content": user}])
        return msg.content[0].text.strip()
    ollama_model = model or _get_ollama_model(lang)
    temp = 0.3 if lang != "en" else 0.2
    rep_penalty = 1.2 if lang != "en" else 1.15
    options = {
        "temperature": temp,
        "top_p": 0.9,
        "repeat_penalty": rep_penalty,
        "num_predict": max_tokens,
    }
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    try:
        r = _session.post(
            ollama_url + "/api/chat",
            json={"model": ollama_model, "stream": False,
                  "options": options,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=300)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except Exception as e:
        _handle_ollama_error(e)
        default_model = os.getenv("OLLAMA_MODEL", "llama3.2").strip() or "llama3.2"
        if ollama_model.split(":")[0] != default_model.split(":")[0]:
            try:
                r = _session.post(
                    ollama_url + "/api/chat",
                    json={"model": default_model, "stream": False,
                          "options": options,
                          "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                    timeout=300)
                r.raise_for_status()
                return r.json()["message"]["content"].strip()
            except Exception as e2:
                _handle_ollama_error(e2)
                raise e2
        raise


def stream_complete(system, user, max_tokens=500, model=None, lang="en"):
    """Yield the answer piece by piece."""
    if PROVIDER == "anthropic":
        client = _get_anthropic_client()
        m = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        with client.messages.stream(
                model=m, max_tokens=max_tokens,
                temperature=0.2, system=system, messages=[{"role": "user", "content": user}]) as s:
            yield from s.text_stream
        return
    ollama_model = model or _get_ollama_model(lang)
    temp = 0.3 if lang != "en" else 0.2
    rep_penalty = 1.2 if lang != "en" else 1.15
    options = {
        "temperature": temp,
        "top_p": 0.9,
        "repeat_penalty": rep_penalty,
        "num_predict": max_tokens,
    }
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    try:
        with _session.post(
                ollama_url + "/api/chat",
                json={"model": ollama_model, "stream": True,
                      "options": options,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                stream=True, timeout=300) as r:
            r.raise_for_status()
            for raw_line in r.iter_lines():
                if not raw_line:
                    continue
                line_str = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else raw_line
                d = json.loads(line_str)
                piece = d.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if d.get("done"):
                    break
    except Exception as e:
        _handle_ollama_error(e)
        default_model = os.getenv("OLLAMA_MODEL", "llama3.2").strip() or "llama3.2"
        if ollama_model.split(":")[0] != default_model.split(":")[0]:
            try:
                with _session.post(
                        ollama_url + "/api/chat",
                        json={"model": default_model, "stream": True,
                              "options": options,
                              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                        stream=True, timeout=300) as r:
                    r.raise_for_status()
                    for raw_line in r.iter_lines():
                        if not raw_line:
                            continue
                        line_str = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else raw_line
                        d = json.loads(line_str)
                        piece = d.get("message", {}).get("content", "")
                        if piece:
                            yield piece
                        if d.get("done"):
                            break
            except Exception as e2:
                _handle_ollama_error(e2)
                raise e2
        else:
            raise


# ---------------------------------------------------------------- pipeline
def translate_to_english(question: str, lang: str = "en") -> str:
    """Translate non-English question into an English query for vector/BM25 retrieval."""
    if lang == "en" and not (re.search(r"[\u0C80-\u0CFF]", question) or re.search(r"[\u0900-\u097F]", question)):
        return question
    try:
        raw = complete(
            TRANSLATE_TO_ENGLISH_PROMPT,
            f"Question:\n{question}\n\nEnglish search query:",
            max_tokens=80,
            lang=lang
        )
        if not raw or not raw.strip():
            print(f"[CampusGenie] Translated query ({lang} -> en) was empty. Falling back to original.")
            return question
        first_line = raw.strip().splitlines()[0]
        first_line = re.sub(r'^(?:english\s+)?(?:search\s+query|translation|query):\s*', '', first_line, flags=re.I)
        translated = re.sub(r'^["\'\-\*\s]+|["\'\s]+$', '', first_line)
        # If translated is empty or still contains non-ASCII script (Kannada / Devanagari), fall back cleanly
        if not translated or re.search(r"[\u0C80-\u0CFF\u0900-\u097F]", translated) or len(translated) < 3:
            print(f"[CampusGenie] Translated query ({lang} -> en) invalid: {translated!r}. Falling back to original.")
            return question
        print(f"[CampusGenie] Translated query ({lang} -> en): {translated!r}")
        return translated
    except RuntimeError as re_err:
        if "Local Ollama service is not running" in str(re_err):
            raise
        return question
    except Exception as e:
        _handle_ollama_error(e)
        print(f"[CampusGenie] Translation error ({lang} -> en): {e}. Falling back to original.")
        return question


def rewrite_question(history, question, lang="en"):
    """Turn a follow-up like 'and for labs?' into a standalone question using chat history."""
    if not history:
        return question
    convo = "\n".join(f"{'Student' if h['role'] == 'user' else 'Assistant'}: {h['content'][:300]}"
                      for h in history[-4:])
    try:
        out = complete(REWRITE_PROMPT, f"Conversation:\n{convo}\n\nLatest message: {question}\n\nStandalone question:", 80, lang=lang)
        out = out.strip().strip('"').splitlines()[0].strip() if out.strip() else ""
        return out if 3 < len(out) < 300 else question
    except Exception:
        return question


def build_prompt(question, passages):
    ctx = "\n\n".join(f"Passage {i} ({p['title']}):\n{p['text']}" for i, p in enumerate(passages, 1))
    return f"Context:\n{ctx}\n\nStudent question: {question}\n\nAnswer:"


def make_sources(passages):
    out, seen = [], set()
    for p in passages:
        if p["title"] in seen:
            continue
        seen.add(p["title"])
        out.append({"id": len(out) + 1, "title": p["title"], "file": p["file"], "url": p["url"],
                    "page": p.get("page", 1),
                    "score": round(p["score"], 3),
                    "snippet": p["text"][:260] + ("..." if len(p["text"]) > 260 else "")})
    return out


# Phrases and patterns that mean "the documents do not contain the answer".
REFUSAL_RE = re.compile(
    r"(can'?t|cannot|unable to|couldn'?t)\s+(confirm|find|answer|determine)"
    r"|\b(not|no|n't|isn't|aren't)\b.{0,35}\b(mention|specif|stated?|provid|contain|includ|availab|list|found|cover|say)"
    r"|\bno (information|mention|details?)\b"
    r"|don'?t have (any )?(information|details)", re.I)


def _abstained(text):
    """True if the model declined to answer. Only the FIRST sentence is checked,
    so a valid answer that says 'not specified' later on is not mistaken for a refusal."""
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return bool(REFUSAL_RE.search(first))


def calculate_confidence(passages, abstained: bool) -> str:
    """Calculate confidence level: high, medium, low, or none."""
    if abstained or not passages:
        return "none"
    top_rerank = passages[0].get("rerank_score")
    if top_rerank is not None:
        if top_rerank >= 1.0:
            return "high"
        elif top_rerank >= -0.5:
            return "medium"
        elif top_rerank >= -2.0:
            return "low"
        return "none"
    top_score = max((p.get("score", 0.0) for p in passages), default=0.0)
    if top_score >= 0.55:
        return "high"
    elif top_score >= 0.38:
        return "medium"
    elif top_score >= MIN_SCORE:
        return "low"
    return "none"


# Topic-based follow-up pools for zero-LLM-cost suggestions
TOPIC_FOLLOWUPS = {
    "attendance": [
        "What reasons are accepted for attendance condonation?",
        "Who approves the condonation of attendance shortage?",
        "What is an NE grade and how does it affect exams?",
    ],
    "condonation": [
        "What is the minimum attendance required for condonation?",
        "What medical certificate is needed for condonation?",
        "Who approves attendance condonation at DSU?",
    ],
    "exam": [
        "What is the weightage of internal assessment and semester end exam?",
        "What are the rules and criteria for makeup examinations?",
        "What items are strictly prohibited inside the exam hall?",
    ],
    "grade": [
        "How do I convert CGPA to percentage?",
        "What is the minimum percentage required to pass a course?",
        "What does an F or NE grade mean on the grade card?",
    ],
    "cgpa": [
        "What is the formula to convert CGPA to percentage?",
        "What is the minimum CGPA required for degree award?",
        "What are the criteria for distinction and first class?",
    ],
    "course": [
        "Which subjects are prescribed in the MCA 3rd semester?",
        "How many total credits are required for the MCA program?",
        "What are the guidelines for elective courses?",
    ],
    "scheme": [
        "Which subjects are in semester 3 of MCA?",
        "How many credits are allocated per semester in the MCA scheme?",
        "What are the project work requirements?",
    ],
    "library": [
        "What are the library working hours and borrowing limits?",
        "How many books can a student borrow from the library?",
        "How do students access digital resources and IEEE journals?",
    ],
    "admission": [
        "What is the qualifying degree requirement for MCA?",
        "What is the minimum percentage required for eligibility?",
        "Is mathematics compulsory in 10+2 or graduation for MCA?",
    ],
    "progression": [
        "What are the vertical progression criteria between semesters?",
        "What is the maximum duration allowed to complete the degree?",
        "What happens if a student has backlogs?",
    ],
    "conduct": [
        "What is the department dress code policy?",
        "What are the regulations on the use of mobile phones?",
        "What actions are taken for academic malpractice?",
    ],
}


TOPIC_FOLLOWUPS_KN = {
    "attendance": [
        "ಹಾಜರಾತಿ ಕೊರತೆಗೆ ಕ್ಷಮಾದಾನ (condonation) ಪಡೆಯಲು ಏನು ನಿಯಮಗಳಿವೆ?",
        "ಹಾಜರಾತಿ ಕೊರತೆಯನ್ನು ಯಾರು ಅನುಮೋದಿಸುತ್ತಾರೆ?",
        "NE ಗ್ರೇಡ್ ಎಂದರೇನು ಮತ್ತು ಅದು ಪರೀಕ್ಷೆಯ ಮೇಲೆ ಹೇಗೆ ಪರಿಣಾಮ ಬೀರುತ್ತದೆ?",
    ],
    "condonation": [
        "ಹಾಜರಾತಿ ಕ್ಷಮಾದಾನಕ್ಕೆ ಕನಿಷ್ಠ ಎಷ್ಟು ಹಾಜರಾತಿ ಇರಬೇಕು?",
        "ಹಾಜರಾತಿ ಕೊರತೆಗೆ ಯಾವ ವೈದ್ಯಕೀಯ ಪ್ರಮಾಣಪತ್ರ ಬೇಕು?",
        "DSU ನಲ್ಲಿ ಹಾಜರಾತಿ ಕ್ಷಮಾದಾನವನ್ನು ಯಾರು ಅನುಮೋದಿಸುತ್ತಾರೆ?",
    ],
    "exam": [
        "ಆಂತರಿಕ ಮೌಲ್ಯಮಾಪನ ಮತ್ತು ಸೆಮಿಸ್ಟರ್ ಪರೀಕ್ಷೆಯ ಅಂಕಗಳ ತೂಕ ಎಷ್ಟು?",
        "ಮೇಕ್-ಅಪ್ ಪರೀಕ್ಷೆಯ ನಿಯಮಗಳು ಮತ್ತು ಮಾನದಂಡಗಳು ಯಾವುವು?",
        "ಪರೀಕ್ಷಾ ಕೊಠಡಿಯಲ್ಲಿ ಯಾವ ವಸ್ತುಗಳನ್ನು ನಿಷೇಧಿಸಲಾಗಿದೆ?",
    ],
    "grade": [
        "CGPA ಅನ್ನು ಶೇಕಡಾವಾರುಗೆ ಹೇಗೆ ಪರಿವರ್ತಿಸುವುದು?",
        "ಕೋರ್ಸ್‌ನಲ್ಲಿ ಉತ್ತೀರ್ಣರಾಗಲು ಕನಿಷ್ಠ ಶೇಕಡಾವಾರು ಎಷ್ಟು?",
        "ಗ್ರೇಡ್ ಕಾರ್ಡ್‌ನಲ್ಲಿ F ಅಥವಾ NE ಗ್ರೇಡ್ ಅರ್ಥವೇನು?",
    ],
    "cgpa": [
        "CGPA ಅನ್ನು ಶೇಕಡಾವಾರು ಪರಿವರ್ತಿಸುವ ಸೂತ್ರ ಯಾವುದು?",
        "ಪದವಿ ಪಡೆಯಲು ಕನಿಷ್ಠ ಎಷ್ಟು CGPA ಅಗತ್ಯವಿದೆ?",
        "ಡಿಸ್ಟಿಂಕ್ಷನ್ ಮತ್ತು ಪ್ರಥಮ ದರ್ಜೆ ಪಡೆಯುವ ಮಾನದಂಡಗಳು ಯಾವುವು?",
    ],
    "course": [
        "MCA 3ನೇ ಸೆಮಿಸ್ಟರ್‌ನಲ್ಲಿ ಯಾವ ವಿಷಯಗಳಿವೆ?",
        "MCA ಪದವಿಗೆ ಒಟ್ಟು ಎಷ್ಟು ಕ್ರೆಡಿಟ್‌ಗಳು ಬೇಕು?",
        "ಐಚ್ಛಿಕ ಕೋರ್ಸ್‌ಗಳ (electives) ಮಾರ್ಗಸೂಚಿಗಳು ಯಾವುವು?",
    ],
    "scheme": [
        "MCA 3ನೇ ಸೆಮಿಸ್ಟರ್‌ನಲ್ಲಿ ಯಾವ ವಿಷಯಗಳನ್ನು ನಿಗದಿಪಡಿಸಲಾಗಿದೆ?",
        "MCA ಸ್ಕೀಮ್‌ನಲ್ಲಿ ಪ್ರತಿ ಸೆಮಿಸ್ಟರ್‌ಗೆ ಎಷ್ಟು ಕ್ರೆಡಿಟ್‌ಗಳನ್ನು ನಿಗದಿಪಡಿಸಲಾಗಿದೆ?",
        "ಪ್ರಾಜೆಕ್ಟ್ ವರ್ಕ್ ನಿಯಮಗಳು ಯಾವುವು?",
    ],
    "library": [
        "ಗ್ರಂಥಾಲಯದ ಕೆಲಸದ ಸಮಯ ಮತ್ತು ಪುಸ್ತಕ ಎರವಲು ಮಿತಿ ಎಷ್ಟು?",
        "ವಿದ್ಯಾರ್ಥಿಯು ಗ್ರಂಥಾಲಯದಿಂದ ಎಷ್ಟು ಪುಸ್ತಕಗಳನ್ನು ಪಡೆಯಬಹುದು?",
        "IEEE ಜರ್ನಲ್‌ಗಳು ಮತ್ತು ಡಿಜಿಟಲ್ ಸಂಪನ್ಮೂಲಗಳನ್ನು ಹೇಗೆ ಪ್ರವೇಶಿಸುವುದು?",
    ],
    "admission": [
        "MCA ಪ್ರವೇಶಕ್ಕೆ ಕನಿಷ್ಠ ಅರ್ಹತೆ ಏನು?",
        "ಪ್ರವೇಶಕ್ಕೆ ಅಗತ್ಯವಿರುವ ಕನಿಷ್ಠ ಶೇಕಡಾವಾರು ಎಷ್ಟು?",
        "MCA ಪ್ರವೇಶಕ್ಕೆ ಗಣಿತಶಾಸ್ತ್ರ ಕಡ್ಡಾಯವೇ?",
    ],
    "progression": [
        "ಸೆಮಿಸ್ಟರ್‌ಗಳ ನಡುವೆ ಮುಂದಿನ ಹಂತಕ್ಕೆ ಹೋಗಲು ನಿಯಮಗಳೇನು?",
        "ಪದವಿ ಪೂರ್ಣಗೊಳಿಸಲು ಗರಿಷ್ಠ ಎಷ್ಟು ಅವಧಿ ನೀಡಲಾಗುತ್ತದೆ?",
        "ವಿದ್ಯಾರ್ಥಿಗೆ ಬ್ಯಾಕ್‌ಲಾಗ್‌ಗಳಿದ್ದರೆ ಏನಾಗುತ್ತದೆ?",
    ],
    "conduct": [
        "ವಿಭಾಗದ ಡ್ರೆಸ್ ಕೋಡ್ ನೀತಿ ಏನು?",
        "ಮೊಬೈಲ್ ಫೋನ್ ಬಳಕೆ ನಿಯಮಗಳು ಯಾವುವು?",
        "ಶೈಕ್ಷಣಿಕ ಅಕ್ರಮಗಳಿಗೆ ಯಾವ ಕ್ರಮ ತೆಗೆದುಕೊಳ್ಳಲಾಗುತ್ತದೆ?",
    ],
}

TOPIC_FOLLOWUPS_HI = {
    "attendance": [
        "उपस्थिति छूट (condonation) के लिए क्या नियम हैं?",
        "उपस्थिति की कमी को कौन मंजूरी देता है?",
        "NE ग्रेड क्या है और यह परीक्षा को कैसे प्रभावित करता है?",
    ],
    "condonation": [
        "उपस्थिति छूट के लिए न्यूनतम कितनी उपस्थिति आवश्यक है?",
        "उपस्थिति छूट के लिए कौन सा मेडिकल प्रमाण पत्र चाहिए?",
        "DSU में उपस्थिति छूट को कौन अनुमोदित करता है?",
    ],
    "exam": [
        "इंटरनल असेसमेंट और सेमेस्टर परीक्षा का वेटेज क्या है?",
        "मेक-अप परीक्षा के नियम और पात्रता क्या हैं?",
        "परीक्षा हॉल में कौन सी वस्तुएं प्रतिबंधित हैं?",
    ],
    "grade": [
        "CGPA को प्रतिशत में कैसे बदलें?",
        "किसी विषय में पास होने के लिए न्यूनतम प्रतिशत कितना है?",
        "ग्रेड कार्ड में F या NE ग्रेड का क्या मतलब है?",
    ],
    "cgpa": [
        "CGPA को प्रतिशत में बदलने का सूत्र क्या है?",
        "डिग्री के लिए न्यूनतम CGPA कितना होना चाहिए?",
        "डिस्टिंक्शन और फर्स्ट क्लास के मानदंड क्या हैं?",
    ],
    "course": [
        "MCA तीसरे सेमेस्टर में कौन से विषय हैं?",
        "MCA डिग्री के लिए कुल कितने क्रेडिट आवश्यक हैं?",
        "इलेक्टिव विषयों के दिशा-निर्देश क्या हैं?",
    ],
    "scheme": [
        "MCA सेमेस्टर 3 में कौन से विषय शामिल हैं?",
        "MCA स्कीम में प्रति सेमेस्टर कितने क्रेडिट आवंटित हैं?",
        "प्रोजेक्ट कार्य की आवश्यकताएं क्या हैं?",
    ],
    "library": [
        "लाइब्रेरी का समय और पुस्तक जारी करने की सीमा क्या है?",
        "एक छात्र लाइब्रेरी से कितनी किताबें ले सकता है?",
        "डिजिटल संसाधनों और IEEE पत्रिकाओं तक कैसे पहुंचें?",
    ],
    "admission": [
        "MCA प्रवेश के लिए न्यूनतम पात्रता क्या है?",
        "प्रवेश के लिए न्यूनतम प्रतिशत कितना आवश्यक है?",
        "क्या MCA के लिए 10+2 या ग्रेजुएशन में गणित अनिवार्य है?",
    ],
    "progression": [
        "सेमेस्टर के बीच वर्टिकल प्रोग्रेशन के नियम क्या हैं?",
        "डिग्री पूरी करने के लिए अधिकतम कितनी अवधि मिलती है?",
        "यदि किसी छात्र का बैकलॉग है तो क्या होगा?",
    ],
    "conduct": [
        "विभाग की ड्रेस कोड नीति क्या है?",
        "मोबाइल फोन के उपयोग पर क्या नियम हैं?",
        "शैक्षणिक कदाचार पर क्या कार्रवाई की जाती है?",
    ],
}

FALLBACK_FOLLOWUPS_KN = [
    "ಪರೀಕ್ಷೆ ಬರೆಯಲು ಎಷ್ಟು ಹಾಜರಾತಿ ಬೇಕು?",
    "CGPA ಅನ್ನು ಶೇಕಡಾವಾರುಗೆ ಹೇಗೆ ಪರಿವರ್ತಿಸುವುದು?",
    "ಆಂತರಿಕ ಮೌಲ್ಯಮಾಪನ ಮತ್ತು ಸೆಮಿಸ್ಟರ್ ಪರೀಕ್ಷೆಯ ಅಂಕಗಳ ತೂಕ ಎಷ್ಟು?",
    "ಹಾಜರಾತಿ ಕೊರತೆಗೆ ಕ್ಷಮಾದಾನ ಪಡೆಯಲು ಯಾವ ಕಾರಣಗಳನ್ನು ಒಪ್ಪಿಕೊಳ್ಳಲಾಗುತ್ತದೆ?",
]

FALLBACK_FOLLOWUPS_HI = [
    "परीक्षा में बैठने के लिए कितनी उपस्थिति चाहिए?",
    "CGPA को प्रतिशत में कैसे बदलें?",
    "इंटरनल असेसमेंट और सेमेस्टर परीक्षा का वेटेज क्या है?",
    "उपस्थिति छूट के लिए कौन से कारण स्वीकार किए जाते हैं?",
]


def suggest_followups(passages, question, lang="en"):
    """Return 2-3 short related follow-up questions based on retrieved passages and question topics in target language."""
    if not passages:
        return []

    lang = (lang or "en").lower().strip()
    if lang == "kn":
        topic_map = TOPIC_FOLLOWUPS_KN
        fallback_list = FALLBACK_FOLLOWUPS_KN
    elif lang == "hi":
        topic_map = TOPIC_FOLLOWUPS_HI
        fallback_list = FALLBACK_FOLLOWUPS_HI
    else:
        topic_map = TOPIC_FOLLOWUPS
        fallback_list = [
            "What attendance percentage do I need to write the end semester exam?",
            "How do I convert CGPA to percentage?",
            "What is the weightage of internal assessment and semester end exam?",
            "What reasons are accepted for attendance condonation?",
        ]

    q_tokens = set(tok(question))
    context_text = " ".join([p.get("title", "") + " " + p.get("text", "") for p in passages[:2]]).lower()
    q_lower = question.lower()

    candidates = []
    seen = set()

    for key, qs in topic_map.items():
        if key in q_lower or key in context_text:
            for cand in qs:
                cand_clean = cand.strip()
                if cand_clean in seen:
                    continue
                cand_tokens = set(tok(cand_clean))
                overlap = len(cand_tokens & q_tokens) / max(len(cand_tokens), 1)
                if overlap > 0.65:
                    continue
                seen.add(cand_clean)
                candidates.append(cand_clean)

    if len(candidates) < 2:
        for fb in fallback_list:
            if fb not in seen:
                fb_tokens = set(tok(fb))
                overlap = len(fb_tokens & q_tokens) / max(len(fb_tokens), 1)
                if overlap <= 0.65:
                    seen.add(fb)
                    candidates.append(fb)
            if len(candidates) >= 3:
                break

    return candidates[:3]


def _clean_markdown(text: str) -> str:
    """Remove Markdown formatting characters (*, _, `, #, ~) from string."""
    t = re.sub(r"[*_`#~]", "", text)
    return re.sub(r"\s+", " ", t).strip()


def _has_repetition(text: str) -> bool:
    """Detect if the tail of the text is stuck in a repeating pattern loop (1-6 char pattern repeated 4+ times)."""
    if len(text) < 12:
        return False
    tail = text[-24:]
    for p in range(1, 7):
        target = tail[-p:]
        if target * 4 == tail[-p * 4:]:
            return True
    return False


MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _parse_date_components(y, mo, d):
    try:
        dt = datetime.date(int(y), int(mo), int(d))
        return dt.strftime("%Y-%m-%d"), dt.strftime("%d %b %Y").lstrip("0")
    except Exception:
        return None, None


def extract_deadlines(answer_text: str, question: str) -> list[dict]:
    """Extract up to 3 concrete dates/deadlines from answer text (zero LLM cost)."""
    if not answer_text or len(answer_text) < 5:
        return []

    month_names = "|".join(MONTHS.keys())
    pat_dmy_word = re.compile(rf"\b(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+({month_names})[,\s]+(202\d)\b", re.I)
    pat_mdy_word = re.compile(rf"\b({month_names})\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[,\s]+(202\d)\b", re.I)
    pat_iso = re.compile(r"\b(202\d)-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])\b")
    pat_dmy_num = re.compile(r"\b(0?[1-9]|[12]\d|3[01])[./-](0?[1-9]|1[0-2])[./-](202\d)\b")

    sentences = re.split(r"(?<=[.!?\n])\s+", answer_text)
    found = []
    seen_dates = set()
    q_clean = re.sub(r"^(what|when|is|how|can|who|where|why)\s+(is|are|the|a|to)?\s*", "", question.strip(), flags=re.I)
    q_clean = re.sub(r"[^\w\s-]", "", q_clean).strip()
    default_title = (q_clean[:45].strip().title() if q_clean else "DSU University Event")

    for sent in sentences:
        s_clean = sent.strip()
        if not s_clean:
            continue
        matches = []
        for m in pat_dmy_word.finditer(s_clean):
            y, mo, d = m.group(3), MONTHS[m.group(2).lower()], m.group(1)
            matches.append((m.start(), y, mo, d))
        for m in pat_mdy_word.finditer(s_clean):
            y, mo, d = m.group(3), MONTHS[m.group(1).lower()], m.group(2)
            matches.append((m.start(), y, mo, d))
        for m in pat_iso.finditer(s_clean):
            y, mo, d = m.group(1), m.group(2), m.group(3)
            matches.append((m.start(), y, mo, d))
        for m in pat_dmy_num.finditer(s_clean):
            y, mo, d = m.group(3), m.group(2), m.group(1)
            matches.append((m.start(), y, mo, d))

        for _, y, mo, d in sorted(matches, key=lambda x: x[0]):
            iso_d, disp_d = _parse_date_components(y, mo, d)
            if not iso_d or iso_d in seen_dates:
                continue
            seen_dates.add(iso_d)

            title = default_title
            s_lower = s_clean.lower()
            if "exam" in s_lower and ("fee" in s_lower or "fine" in s_lower):
                title = "Exam Fee Payment Deadline"
            elif "makeup" in s_lower or "make-up" in s_lower:
                title = "Makeup Examination Date"
            elif "register" in s_lower or "registration" in s_lower:
                title = "Registration Deadline"
            elif "submission" in s_lower or "submit" in s_lower:
                title = "Submission Deadline"
            elif "exam" in s_lower:
                title = "Examination Date"
            elif "fee" in s_lower or "fine" in s_lower:
                title = "Fee Payment Deadline"

            desc_clean = _clean_markdown(s_clean[:200])

            dt_obj = datetime.date(int(y), int(mo), int(d))
            dt_next = dt_obj + datetime.timedelta(days=1)
            dates_param = f"{dt_obj.strftime('%Y%m%d')}/{dt_next.strftime('%Y%m%d')}"
            gcal_url = (
                "https://calendar.google.com/calendar/render?action=TEMPLATE&text="
                + urllib.parse.quote(title)
                + "&dates="
                + dates_param
                + "&details="
                + urllib.parse.quote(desc_clean)
            )

            found.append({
                "title": title,
                "date": iso_d,
                "display_date": disp_d,
                "description": desc_clean,
                "gcal_url": gcal_url,
            })
            if len(found) >= 3:
                return found

    return found


def stream_answer(question, history=None, lang="en"):
    """Yield ('rewrite'|'token'|'done', data) events."""
    t0 = time.time()
    # Normalize and validate language
    lang = (lang or "en").lower().strip()
    if lang not in ("en", "kn", "hi"):
        lang = "en"
    if lang == "en":
        detected = detect_lang(question)
        if detected in ("kn", "hi"):
            lang = detected

    fallback_text = FALLBACK_BY_LANG.get(lang, FALLBACK)

    standalone = rewrite_question(history or [], question, lang=lang)

    search_query = standalone
    if lang != "en":
        search_query = translate_to_english(standalone, lang=lang)

    changed = ""
    if search_query.strip().lower() != question.strip().lower():
        changed = search_query
    elif standalone.strip().lower() != question.strip().lower():
        changed = standalone

    if changed:
        yield "rewrite", changed

    passages = retrieve(search_query)
    if not passages:
        yield "done", {"answer": fallback_text, "sources": [], "abstained": True,
                       "rewritten": changed, "latency_s": round(time.time() - t0, 2),
                       "confidence": "none", "followups": [], "deadlines": [], "lang": lang}
        return

    sys_prompt = SYSTEM_PROMPT
    if lang in LANG_PROMPT_ADDITIONS:
        sys_prompt += LANG_PROMPT_ADDITIONS[lang]

    user_prompt = build_prompt(standalone, passages)
    text = ""
    repetition_detected = False
    for piece in stream_complete(sys_prompt, user_prompt, lang=lang):
        text += piece
        if _has_repetition(text):
            repetition_detected = True
            break
        yield "token", piece

    if repetition_detected:
        print(f"[CampusGenie] Repetition loop caught in generation for lang='{lang}'. Falling back cleanly.")
        yield "done", {"answer": fallback_text, "sources": [], "abstained": True,
                       "rewritten": changed, "latency_s": round(time.time() - t0, 2),
                       "confidence": "none", "followups": [], "deadlines": [], "lang": lang}
        return

    text = text.strip()
    ab = _abstained(text)
    confidence = calculate_confidence(passages, ab)
    followups = suggest_followups(passages, standalone, lang=lang) if not ab else []
    deadlines = extract_deadlines(text, standalone) if not ab else []
    final_answer = fallback_text if ab else text

    yield "done", {"answer": final_answer, "sources": [] if ab else make_sources(passages),
                   "abstained": ab, "rewritten": changed, "latency_s": round(time.time() - t0, 2),
                   "confidence": confidence, "followups": followups,
                   "deadlines": deadlines, "lang": lang}


def answer(question, history=None, lang="en"):
    """Non-streaming version (used by evaluate.py)."""
    final = {}
    for ev, data in stream_answer(question, history, lang=lang):
        if ev == "done":
            final = data
    return final
