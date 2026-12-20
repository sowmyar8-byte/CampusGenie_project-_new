"""Read documents in data/, split into section-sized chunks, embed, save the index."""
import importlib.util
import json
import logging
import os
import re
import threading
from pathlib import Path

import numpy as np

import rag

logger = logging.getLogger(__name__)

MAX_WORDS, OVERLAP = 160, 25

_ocr_engine = None
_ocr_lock = threading.Lock()


def _parse_ocr_max_pages() -> int:
    raw = (os.getenv("OCR_MAX_PAGES") or "").strip()
    try:
        return max(0, int(raw)) if raw else 15
    except ValueError:
        logger.warning("Invalid OCR_MAX_PAGES=%r; using default 15", raw)
        return 15


OCR_MAX_PAGES = _parse_ocr_max_pages()


def is_ocr_available() -> bool:
    """Check whether optional OCR backends (rapidocr-onnxruntime or easyocr) + pypdfium2 are importable."""
    has_pdfium = importlib.util.find_spec("pypdfium2") is not None
    has_backend = (
        importlib.util.find_spec("rapidocr_onnxruntime") is not None
        or importlib.util.find_spec("easyocr") is not None
    )
    return bool(has_pdfium and has_backend)


def _get_ocr():
    """Thread-safe lazy initialization of optional OCR engine."""
    global _ocr_engine
    if _ocr_engine is None:
        with _ocr_lock:
            if _ocr_engine is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                    _ocr_engine = RapidOCR()
                except ImportError:
                    try:
                        import easyocr
                        _ocr_engine = easyocr.Reader(["en"], gpu=False)
                    except ImportError as exc:
                        raise RuntimeError(
                            "Optional OCR engine not installed. Text-based PDFs/TXT/MD work normally; "
                            "for scanned PDFs install rapidocr-onnxruntime (Python 3.11/3.12) or easyocr."
                        ) from exc
    return _ocr_engine


def ocr_pdf_page(path: Path, page_index: int) -> str:
    """Render PDF page to an image and run OCR (scale ~3.0 for crisp text)."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError("pypdfium2 is required for PDF page OCR. Run 'pip install pypdfium2'.") from exc

    pdf = pdfium.PdfDocument(str(path))
    try:
        if page_index < 0 or page_index >= len(pdf):
            return ""
        page = pdf[page_index]
        pil_image = page.render(scale=3.0).to_pil()
    finally:
        pdf.close()

    ocr = _get_ocr()
    img_np = np.array(pil_image)
    if callable(ocr):  # RapidOCR
        res, _ = ocr(img_np)
        if not res:
            return ""
        raw_text = "\n".join(item[1] for item in res if len(item) > 1 and item[1].strip()).strip()
    else:  # easyocr
        res = ocr.readtext(img_np, detail=0)
        raw_text = "\n".join(res).strip()

    # Clean up common OCR noise before date ordinals (e.g. 'j1st' -> '1st', '|1st' -> '1st')
    cleaned = re.sub(r'(?<=\s)[j|/\\!](1st|2nd|3rd|[0-9]+th)\b', r'\1', raw_text, flags=re.I)
    cleaned = re.sub(r'\b[j|/\\!](1st|2nd|3rd|[0-9]+th)\b', r'\1', cleaned, flags=re.I)
    return cleaned


def read_pages(path: Path, stats: dict = None):
    """Read pages from document, with optional page-level OCR fallback for scanned PDF pages."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("pypdf is required to process PDF files. Run 'pip install pypdf'.") from exc
        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                try:
                    decrypt_result = reader.decrypt("")
                except Exception as exc:
                    raise RuntimeError("PDF is encrypted or password-protected.") from exc
                if not decrypt_result:
                    raise RuntimeError("PDF is encrypted or password-protected.")

            ocr_pages_used = 0
            ocr_warned = False
            for idx, page in enumerate(reader.pages):
                page_num = idx + 1
                txt = page.extract_text() or ""
                # If page has fewer than 25 non-whitespace chars, fall back to optional OCR
                non_ws = len("".join(txt.split()))
                if non_ws < 25 and ocr_pages_used < OCR_MAX_PAGES:
                    if not is_ocr_available():
                        if not ocr_warned:
                            logger.warning(
                                "Skipping OCR for scanned page in '%s': optional OCR backend not installed.",
                                path.name,
                            )
                            ocr_warned = True
                    else:
                        try:
                            ocr_txt = ocr_pdf_page(path, idx)
                            if len("".join(ocr_txt.split())) > non_ws:
                                txt = ocr_txt
                                ocr_pages_used += 1
                                if stats is not None:
                                    stats["ocr_pages"] = stats.get("ocr_pages", 0) + 1
                        except Exception as exc:
                            logger.warning("OCR failed on %s page %d: %s", path.name, page_num, exc)
                yield page_num, txt
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"Could not read PDF '{path.name}': {e}") from e
    else:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


def parse_header(text: str):
    """Optional 'TITLE:' and 'SOURCE:' lines at the top of a document."""
    title = url = None
    body = []
    for line in text.splitlines():
        if line.startswith("TITLE:") and title is None:
            title = line[6:].strip()
        elif line.startswith("SOURCE:") and url is None:
            url = line[7:].strip()
        else:
            body.append(line)
    return title, url, "\n".join(body).strip()


def windows(words):
    step = MAX_WORDS - OVERLAP
    for i in range(0, len(words), step):
        yield " ".join(words[i:i + MAX_WORDS])
        if i + MAX_WORDS >= len(words):
            break


def chunk(text: str):
    """Keep paragraphs (rules/sections) together; merge small ones; window huge ones.
    Falls back to single-newline or sentence splitting when \n\n breaks are absent."""
    text = text.strip()
    if not text:
        return

    if "\n\n" in text:
        units = [p.strip() for p in text.split("\n\n") if p.strip()]
    elif "\n" in text:
        units = [p.strip() for p in text.split("\n") if p.strip()]
    else:
        units = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    cur, n = [], 0
    for p in units:
        if not p:
            continue
        w = len(p.split())
        if w > MAX_WORDS:
            if cur:
                yield "\n\n".join(cur)
                cur, n = [], 0
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
            if len(sentences) > 1:
                sub_cur, sub_n = [], 0
                for s in sentences:
                    sw = len(s.split())
                    if sw > MAX_WORDS:
                        if sub_cur:
                            yield "\n\n".join(sub_cur)
                            sub_cur, sub_n = [], 0
                        yield from windows(s.split())
                        continue
                    if sub_cur and sub_n + sw > MAX_WORDS:
                        yield "\n\n".join(sub_cur)
                        sub_cur, sub_n = [], 0
                    sub_cur.append(s)
                    sub_n += sw
                if sub_cur:
                    yield "\n\n".join(sub_cur)
            else:
                yield from windows(p.split())
            continue
        if cur and n + w > MAX_WORDS:
            yield "\n\n".join(cur)
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        yield "\n\n".join(cur)


def build_index(data_dir: Path = None) -> dict:
    """Read documents in data_dir, split into chunks, embed, and atomically save to index/."""
    target_dir = Path(data_dir) if data_dir is not None else rag.DATA_DIR
    chunks = []
    if not target_dir.exists() or not target_dir.is_dir():
        raise RuntimeError(
            f"Error: data directory '{target_dir}' not found. Please add documents (.pdf, .txt, .md)."
        )
    files = [p for p in sorted(target_dir.iterdir()) if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}]
    if not files:
        raise RuntimeError(f"No supported documents (.pdf, .txt, .md) found in '{target_dir}'.")
    stats_tracker = {"ocr_pages": 0}
    for f in files:
        doc_title, doc_url = None, None
        for page, raw in read_pages(f, stats=stats_tracker):
            title, url, body = parse_header(raw)
            if doc_title is None and title:
                doc_title = title
            if doc_url is None and url:
                doc_url = url
            final_title = title or doc_title or f.stem.replace("_", " ")
            final_url = url or doc_url or ""
            text_to_chunk = body if body.strip() else raw.strip()
            for c in chunk(text_to_chunk):
                chunks.append({"file": f.name, "title": final_title,
                               "url": final_url, "page": page, "text": c})
    if not chunks:
        raise RuntimeError("No readable text chunks could be extracted from the documents.")
    print(f"{len(files)} files -> {len(chunks)} chunks (OCR used on {stats_tracker['ocr_pages']} pages). Embedding...")
    vectors = rag.embed([f"{c['title']}\n{c['text']}" for c in chunks])
    rag.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    tmp_emb = rag.INDEX_DIR / "embeddings.tmp.npy"
    tmp_chunks = rag.INDEX_DIR / "chunks.tmp.json"
    with tmp_emb.open("wb") as fh:
        np.save(fh, vectors)
    tmp_chunks.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_emb, rag.INDEX_DIR / "embeddings.npy")
    os.replace(tmp_chunks, rag.INDEX_DIR / "chunks.json")
    print(f"Index saved to {rag.INDEX_DIR}")
    return {"files": len(files), "chunks": len(chunks), "ocr_pages": stats_tracker["ocr_pages"]}


def main():
    try:
        build_index(rag.DATA_DIR)
    except RuntimeError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
