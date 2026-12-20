import hmac
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from werkzeug.utils import secure_filename

import ingest
import rag

app = Flask(__name__)
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

DATA_DIR = rag.DATA_DIR
FEEDBACK_PATH = rag.BASE_DIR / "feedback.jsonl"

_feedback_lock = threading.Lock()
_index_lock = threading.Lock()

_env_check = rag.validate_env()
for _warn in _env_check["warnings"]:
    app.logger.warning("Configuration warning: %s", _warn)


@app.errorhandler(413)
def request_entity_too_large(error):
    app.logger.warning("Upload rejected: file exceeds 50 MB.")
    return jsonify(error="File too large (max 50 MB)."), 413


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith(("/ask", "/documents", "/upload", "/reload", "/health", "/feedback", "/calendar.ics")):
        return jsonify(error="Endpoint not found."), 404
    return error


@app.errorhandler(500)
def internal_server_error(error):
    app.logger.exception("Unhandled server error: %s", error)
    return jsonify(error="Internal server error."), 500


def check_admin() -> bool:
    """Validate admin token from Authorization header, X-Admin-Token, form data, or JSON payload."""
    admin_token = os.getenv("ADMIN_TOKEN")
    if not admin_token:
        return True
    auth_header = request.headers.get("Authorization", "").strip()
    token = ""
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
    elif auth_header:
        token = auth_header
    if not token:
        token = request.headers.get("X-Admin-Token", "").strip()
    if not token:
        token = request.form.get("token", "").strip()
    if not token:
        raw_tok = (request.get_json(silent=True) or {}).get("token", "")
        token = raw_tok.strip() if isinstance(raw_tok, str) else ""
    return hmac.compare_digest(token, admin_token)


def read_question():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    q_raw = data.get("question")
    q = q_raw.strip() if isinstance(q_raw, str) else ""
    raw_hist = data.get("history")
    hist = [
        {
            "role": "assistant" if h.get("role") == "assistant" else "user",
            "content": str(h.get("content", ""))[:600],
        }
        for h in (raw_hist[-6:] if isinstance(raw_hist, list) else [])
        if isinstance(h, dict)
    ]
    lang_raw = data.get("lang")
    lang = (lang_raw.strip().lower() if isinstance(lang_raw, str) else "en")
    if lang not in ("en", "kn", "hi"):
        lang = "en"
    return q, hist, lang


def _escape_ics(s: str) -> str:
    """Escape characters for RFC 5545 format."""
    return str(s).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n").replace("\r", "")


@app.get("/calendar.ics")
def calendar_ics():
    """Generate and return an RFC 5545 iCalendar (.ics) file with reminder alarm."""
    date_str = (request.args.get("date") or "").strip()
    title = (request.args.get("title") or "DSU University Deadline").strip()
    description = (request.args.get("description") or title).strip()

    if not date_str:
        return jsonify(error="Missing required 'date' parameter (YYYY-MM-DD)."), 400

    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        return jsonify(error="Invalid date format. Expected YYYY-MM-DD."), 400

    dt_next = dt + timedelta(days=1)
    now_utc = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    uid = f"{int(time.time())}-{uuid.uuid4().hex[:8]}@campusgenie"

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//CampusGenie//DSU Student Assistant//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{now_utc}",
        f"DTSTART;VALUE=DATE:{dt.strftime('%Y%m%d')}",
        f"DTEND;VALUE=DATE:{dt_next.strftime('%Y%m%d')}",
        f"SUMMARY:{_escape_ics(title)}",
        f"DESCRIPTION:{_escape_ics(description)}",
        "STATUS:CONFIRMED",
        "BEGIN:VALARM",
        "TRIGGER:-P1D",
        "ACTION:DISPLAY",
        f"DESCRIPTION:Reminder: {_escape_ics(title)} Tomorrow",
        "END:VALARM",
        "END:VEVENT",
        "END:VCALENDAR"
    ]
    ics_body = "\r\n".join(lines) + "\r\n"

    safe_title = re.sub(r"[^\w\s-]", "", title).strip()
    slug = re.sub(r"[-\s]+", "-", safe_title).lower()[:40] or "deadline"
    filename = f"{slug}-{date_str}.ics"

    return Response(
        ics_body,
        mimetype="text/calendar",
        headers={
            "Content-Type": "text/calendar; charset=utf-8",
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/ask")
def ask():
    q, hist, lang = read_question()
    if not q:
        return jsonify(error="Please type a question."), 400
    if len(q) > 500:
        return jsonify(error="Question is too long (max 500 characters)."), 400
    try:
        return jsonify(rag.answer(q, hist, lang=lang))
    except Exception as e:
        msg = str(e)
        if any(k in msg for k in ("Local Ollama service is not running", "Index not found", "ANTHROPIC_API_KEY is not set")):
            return jsonify(error=msg), 503
        return jsonify(error=f"Service error: {e}"), 500


@app.post("/ask_stream")
def ask_stream():
    q, hist, lang = read_question()
    if not q or len(q) > 500:
        return jsonify(error="Please type a question (max 500 characters)."), 400

    def gen():
        try:
            for ev, data in rag.stream_answer(q, hist, lang=lang):
                payload = {"event": ev, "data": data}
                if ev == "rewrite":
                    payload["type"] = "rewrite"
                    payload["question"] = data
                yield "data: " + json.dumps(payload) + "\n\n"
        except Exception as e:
            msg = str(e)
            if any(k in msg for k in ("Local Ollama service is not running", "Index not found", "ANTHROPIC_API_KEY is not set")):
                err_text = msg
            else:
                err_text = f"Service error: {e}"
            yield "data: " + json.dumps({"event": "error", "data": err_text}) + "\n\n"

    return Response(stream_with_context(gen()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/feedback")
def feedback():
    d = request.get_json(silent=True) or {}
    if not isinstance(d, dict):
        return jsonify(error="Invalid JSON payload."), 400
    vote_raw = d.get("vote")
    if vote_raw in ("up", "down"):
        vote = vote_raw
    elif vote_raw in (None, "none", ""):
        vote = None
    else:
        return jsonify(error="Invalid vote. Must be 'up', 'down', or null."), 400

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "vote": vote,
        "question": str(d.get("question", ""))[:500],
        "answer": str(d.get("answer", ""))[:1500]
    }
    with _feedback_lock:
        with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return jsonify(ok=True)


@app.get("/health")
def health():
    chunks_path = rag.INDEX_DIR / "chunks.json"
    embeddings_path = rag.INDEX_DIR / "embeddings.npy"
    index_exists = chunks_path.exists() and embeddings_path.exists()

    chunks_count = 0
    if rag._chunks is not None:
        chunks_count = len(rag._chunks)
    elif index_exists:
        try:
            chunks_count = len(json.loads(chunks_path.read_text(encoding="utf-8")))
        except Exception:
            pass

    ollama_reachable = False
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    try:
        r = rag._session.get(f"{ollama_url}/api/tags", timeout=2.0)
        ollama_reachable = (r.status_code == 200)
    except Exception:
        ollama_reachable = False

    env_status = rag.validate_env()
    overall = "ok" if (index_exists and env_status["valid"]) else "degraded"

    return jsonify({
        "status": overall,
        "index": {
            "exists": index_exists,
            "chunks_count": chunks_count,
            "loaded": rag._chunks is not None,
        },
        "provider": rag.PROVIDER,
        "env": {
            "valid": env_status["valid"],
            "anthropic_key_configured": env_status["anthropic_key_configured"],
            "warnings": env_status["warnings"],
        },
        "models": {
            "embed_model": rag.EMBED_MODEL,
            "rerank_model": rag.RERANK_MODEL if rag.USE_RERANKER else None,
            "ollama_model": os.getenv("OLLAMA_MODEL", "llama3.2"),
            "multilingual_model": os.getenv("MULTILINGUAL_MODEL", "gemma3:4b"),
        },
        "ocr_available": ingest.is_ocr_available(),
        "ollama_reachable": ollama_reachable,
    })


@app.post("/reload")
def reload_index():
    if not check_admin():
        return jsonify(error="Unauthorized: invalid or missing admin token."), 401

    with _index_lock:
        try:
            stats = rag.reload_index()
            return jsonify(ok=True, message="Index reloaded successfully.", stats=stats)
        except Exception as e:
            return jsonify(error=f"Failed to reload index: {e}"), 500


@app.get("/documents")
def list_documents():
    data_dir = DATA_DIR
    chunks_path = rag.INDEX_DIR / "chunks.json"
    chunks_by_file = {}
    if chunks_path.exists():
        try:
            chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
            for c in chunks_data:
                fn = c.get("file")
                if fn:
                    chunks_by_file[fn] = chunks_by_file.get(fn, 0) + 1
        except Exception:
            pass

    docs = []
    if data_dir.exists() and data_dir.is_dir():
        for p in sorted(data_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS:
                docs.append({
                    "name": p.name,
                    "size_kb": round(p.stat().st_size / 1024, 1),
                    "ext": p.suffix.lower(),
                    "chunks": chunks_by_file.get(p.name, 0)
                })

    return jsonify({
        "documents": docs,
        "total_documents": len(docs),
        "total_chunks": sum(d["chunks"] for d in docs),
        "admin_required": bool(os.getenv("ADMIN_TOKEN"))
    })


@app.post("/upload")
def upload_document():
    app.logger.info("POST /upload request received from %s", request.remote_addr)
    if not check_admin():
        app.logger.warning("POST /upload rejected: unauthorized admin token.")
        return jsonify(error="Unauthorized: invalid or missing admin token."), 401

    if "file" not in request.files:
        app.logger.warning("POST /upload rejected: no 'file' field in form.")
        return jsonify(error="No file uploaded. Please provide a 'file' field."), 400

    file = request.files["file"]
    if not file or not file.filename:
        app.logger.warning("POST /upload rejected: empty file or filename.")
        return jsonify(error="No file selected."), 400

    safe_name = secure_filename(file.filename)
    if not safe_name:
        app.logger.warning("POST /upload rejected: invalid filename '%s'.", file.filename)
        return jsonify(error="Invalid filename."), 400

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        app.logger.warning("POST /upload rejected: unsupported extension '%s'.", ext)
        return jsonify(error=f"Unsupported file type '{ext}'. Allowed: .pdf, .txt, .md"), 400

    file.seek(0, os.SEEK_END)
    size = file.tell()
    file.seek(0)
    if size > MAX_FILE_SIZE:
        app.logger.warning("POST /upload rejected: %s size %d exceeds %d bytes", safe_name, size, MAX_FILE_SIZE)
        return jsonify(error="File too large (max 50 MB)."), 413
    if size == 0:
        app.logger.warning("POST /upload rejected: %s is 0 bytes.", safe_name)
        return jsonify(error="File is empty."), 400

    data_dir = DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / safe_name

    with _index_lock:
        backup_path = None
        try:
            with tempfile.TemporaryDirectory(prefix="cg_upload_") as tmp_dir:
                staged = Path(tmp_dir) / safe_name
                app.logger.info("Staging uploaded file '%s' (%0.1f KB)...", safe_name, size / 1024)
                file.save(str(staged))

                # Validate readable text chunks before modifying data/ or the index
                file_stats = {"ocr_pages": 0}
                new_chunks = []
                for _page, raw in ingest.read_pages(staged, stats=file_stats):
                    _title, _url, body = ingest.parse_header(raw)
                    text_to_chunk = body if body.strip() else raw.strip()
                    for c in ingest.chunk(text_to_chunk):
                        new_chunks.append(c)

                ocr_used = file_stats.get("ocr_pages", 0) > 0
                if not new_chunks:
                    ocr_note = (
                        "even after OCR."
                        if ingest.is_ocr_available()
                        else "and optional OCR is not installed (install rapidocr-onnxruntime on Python 3.11/3.12 or easyocr for scanned PDFs)."
                    )
                    app.logger.warning("POST /upload rejected: no readable text found in %s", safe_name)
                    return jsonify(
                        error=f"No readable text found in '{safe_name}' {ocr_note}",
                        ocr_available=ingest.is_ocr_available(),
                    ), 400

                if dest.exists():
                    backup_path = Path(tmp_dir) / f"{safe_name}.bak"
                    shutil.copy2(dest, backup_path)

                shutil.copy2(staged, dest)

                app.logger.info(
                    "Extracted %d chunks from %s (OCR used: %s, %d pages). Rebuilding index...",
                    len(new_chunks), safe_name, ocr_used, file_stats.get("ocr_pages", 0)
                )
                try:
                    stats = ingest.build_index(data_dir)
                    rag.reload_index()
                except Exception:
                    # Restore previous file if one existed, or remove the new file on rebuild failure
                    if backup_path is not None and backup_path.exists():
                        shutil.copy2(backup_path, dest)
                    elif dest.exists():
                        dest.unlink()
                    raise

            app.logger.info(
                "Upload complete: %s successfully indexed (%d total chunks, OCR used: %s)",
                safe_name, stats["chunks"], ocr_used
            )
            ocr_msg = " via OCR" if ocr_used else ""
            return jsonify({
                "ok": True,
                "file": safe_name,
                "files": stats["files"],
                "chunks": stats["chunks"],
                "ocr_used": ocr_used,
                "message": f"Successfully indexed {safe_name}{ocr_msg} ({stats['chunks']} total chunks)."
            })
        except RuntimeError as e:
            msg = str(e)
            app.logger.warning("Upload validation failed for '%s': %s", safe_name, msg)
            status_code = 400 if any(k in msg.lower() for k in ("encrypted", "could not read pdf", "no readable text", "password")) else 500
            return jsonify(error=msg), status_code
        except Exception as e:
            app.logger.exception("Error processing uploaded document '%s': %s", safe_name, e)
            return jsonify(error=f"Failed to process and index document: {e}"), 500


@app.delete("/documents/<filename>")
def delete_document(filename):
    if not check_admin():
        return jsonify(error="Unauthorized: invalid or missing admin token."), 401

    safe_name = secure_filename(filename)
    if not safe_name:
        return jsonify(error="Invalid filename."), 400

    data_dir = DATA_DIR
    target = data_dir / safe_name
    if not target.exists() or not target.is_file():
        return jsonify(error=f"Document '{safe_name}' not found."), 404

    existing_docs = [p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS]
    if len(existing_docs) <= 1:
        return jsonify(error="Cannot delete the last document in the knowledge base. At least one document is required."), 400

    with _index_lock:
        try:
            target.unlink()
            stats = ingest.build_index(data_dir)
            rag.reload_index()
            return jsonify({
                "ok": True,
                "deleted": safe_name,
                "files": stats["files"],
                "chunks": stats["chunks"],
                "message": f"Deleted {safe_name}. Index updated ({stats['chunks']} total chunks)."
            })
        except Exception as e:
            return jsonify(error=f"Failed to rebuild index after deletion: {e}"), 500


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
    port = int(os.getenv("PORT", 5000))
    host = os.getenv("HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=debug_mode, use_reloader=False)
