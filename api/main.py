import sys, os
sys.path.insert(0, r"C:\advanced-rag")

from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional
import hmac, re, shutil, json, queue, threading, chromadb, requests
from ingestion.table_extractor import extract_tables

from ingestion.parser import SUPPORTED_EXTENSIONS, parse_document_cached
from ingestion.chunker import chunk_document
from ingestion.embedder import embed_and_store, get_collection
from ingestion.visual_extractor import (
    delete_collection_visuals,
    extract_visual_tables_to_sqlite,
    extract_visuals,
    resolve_visual_abs_path,
    visuals_to_chunks,
)
from llm.generator import ask, prepare_ask_stream
from config import ENABLE_VISUAL_RAG, PDF_DIR, CHROMA_DIR, OLLAMA_URL, VISUAL_DIR

app = FastAPI(title="Advanced RAG API")


def _warm_reranker_if_cached():
    """Pre-load FlashRank ONNX model only if already cached locally so startup never blocks or hits network."""
    import tempfile
    cache_dir = os.getenv("FLASHRANK_CACHE_DIR", tempfile.gettempdir())
    if os.path.isdir(cache_dir) and any("ms-marco" in name.lower() for name in os.listdir(cache_dir)):
        try:
            from retrieval.retriever import get_reranker
            get_reranker()
        except Exception:
            pass


@app.on_event("startup")
def _startup_warmup():
    threading.Thread(target=_warm_reranker_if_cached, daemon=True).start()

class QueryRequest(BaseModel):
    question: str
    collection: str = "documents"
    session_id: str = "default"


class ResetRequest(BaseModel):
    session_id: str = "default"

class QueryResponse(BaseModel):
    answer: str
    collection: str


def sanitize_collection_name(filename: str) -> str:
    """Convert any supported document filename into a valid ChromaDB collection name."""
    name = os.path.basename(filename)
    lower = name.lower()
    for ext in SUPPORTED_EXTENSIONS:
        if lower.endswith(ext):
            name = name[:-len(ext)]
            break
    name = name.lower()
    name = re.sub(r"[^a-z0-9._-]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = re.sub(r"\.{2,}", ".", name)
    name = name.strip("._-")
    if not name or not name[0].isalnum():
        name = "doc_" + name
    name = name[:512].rstrip("._-")
    if len(name) < 3:
        name = name.ljust(3, "0")
    return name


@app.get("/health")
async def health():
    """Liveness and dependency status endpoint."""
    ollama_base = OLLAMA_URL.split("/api/")[0]
    ollama_ok = False
    try:
        r = requests.get(f"{ollama_base}/api/tags", timeout=2)
        ollama_ok = r.ok
    except requests.RequestException:
        ollama_ok = False

    return {
        "status": "ok",
        "dependencies": {
            "chromadb_dir": os.path.isdir(CHROMA_DIR),
            "groq_api_key_set": bool(os.getenv("GROQ_API_KEY")),
            "openrouter_api_key_set": bool(os.getenv("OPENROUTER_API_KEY")),
            "visual_rag_enabled": ENABLE_VISUAL_RAG,
            "ollama": ollama_ok,
        },
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if not file.filename or ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        raise HTTPException(400, f"Unsupported file format. Allowed: {allowed}")

    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(400, "File too large. Max 50MB.")

    safe_filename = os.path.basename(file.filename)
    save_path = os.path.join(PDF_DIR, safe_filename)

    with open(save_path, "wb") as f:
        f.write(contents)

    collection_name = sanitize_collection_name(safe_filename)

    # Duplicate check flag (only treat as indexed if chunks actually exist)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    existing = {c.name: c for c in client.list_collections()}
    already_exists = collection_name in existing and existing[collection_name].count() > 0

    def progress_stream():
        if already_exists:
            yield json.dumps({"stage": "done", "pct": 100, "msg": "Already indexed!", "collection": collection_name, "chunks": 0}) + "\n"
            return

        try:
            # Step 1 — Parse text with live progress
            ext_label = ext.lstrip(".").upper() or "DOCUMENT"
            yield json.dumps({"stage": "parsing", "pct": 0, "msg": f"Parsing {ext_label}..."}) + "\n"
            parse_q: queue.Queue = queue.Queue()
            parse_holder: dict = {"parsed": None, "error": None}

            def _on_parse_progress(done: int, total: int, msg: str):
                pct = int(done / max(1, total) * 100)
                parse_q.put(("progress", pct, msg))

            def _parse_worker():
                try:
                    parse_holder["parsed"] = parse_document_cached(save_path, progress_callback=_on_parse_progress)
                except Exception as p_exc:
                    parse_holder["error"] = str(p_exc)
                finally:
                    parse_q.put(("done", 100, ""))

            p_worker = threading.Thread(target=_parse_worker, daemon=True)
            p_worker.start()
            while True:
                kind, p_pct, p_msg = parse_q.get()
                if kind == "done":
                    break
                yield json.dumps({"stage": "parsing", "pct": p_pct, "msg": p_msg}) + "\n"
            p_worker.join()

            if parse_holder["error"]:
                raise RuntimeError(f"Parsing failed: {parse_holder['error']}")
            parsed = parse_holder["parsed"]
            yield json.dumps({"stage": "parsing", "pct": 100, "msg": "Parsing complete"}) + "\n"

            # Step 2 — Extract & analyze charts, diagrams, figures, images
            visuals = []
            if ENABLE_VISUAL_RAG:
                yield json.dumps({"stage": "visuals", "pct": 0, "msg": "Detecting charts, diagrams & figures..."}) + "\n"
                ev_queue: queue.Queue = queue.Queue()
                result_holder: dict = {"visuals": [], "error": None}

                def _on_vis_progress(done: int, total: int, msg: str):
                    pct = int(done / max(1, total) * 100)
                    ev_queue.put(("progress", pct, msg))

                def _vis_worker():
                    try:
                        result_holder["visuals"] = extract_visuals(
                            save_path, collection_name, progress_callback=_on_vis_progress
                        )
                    except Exception as vis_exc:
                        result_holder["error"] = str(vis_exc)
                    finally:
                        ev_queue.put(("done", 100, ""))

                worker = threading.Thread(target=_vis_worker, daemon=True)
                worker.start()
                while True:
                    kind, v_pct, v_msg = ev_queue.get()
                    if kind == "done":
                        break
                    yield json.dumps({"stage": "visuals", "pct": v_pct, "msg": v_msg}) + "\n"
                worker.join()

                if result_holder["error"]:
                    raise RuntimeError(f"Visual extraction failed: {result_holder['error']}")
                visuals = result_holder["visuals"]
                yield json.dumps({"stage": "visuals", "pct": 100, "msg": f"{len(visuals)} visual(s) indexed"}) + "\n"

            yield json.dumps({"stage": "chunking", "pct": 0, "msg": "Chunking document..."}) + "\n"
            chunks = chunk_document(parsed)
            if visuals:
                chunks.extend(visuals_to_chunks(visuals, safe_filename, save_path))
            yield json.dumps({"stage": "chunking", "pct": 100, "msg": f"{len(chunks)} chunks created"}) + "\n"

            collection = get_collection(collection_name)
            existing_ids = set(collection.get(include=[])["ids"])
            new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]
            total = len(new_chunks)

            if total == 0:
                yield json.dumps({"stage": "embedding", "pct": 100, "msg": "Already indexed"}) + "\n"
            else:
                batch_size = 10
                for i in range(0, total, batch_size):
                    batch = new_chunks[i:i+batch_size]
                    collection.add(
                        ids=[c["chunk_id"] for c in batch],
                        documents=[c["text"] for c in batch],
                        metadatas=[{k: v for k, v in c.items() if k not in ("chunk_id", "text")} for c in batch]
                    )
                    pct = min(100, int((i + len(batch)) / total * 100))
                    yield json.dumps({"stage": "embedding", "pct": pct, "msg": f"Embedding {i+len(batch)}/{total} chunks..."}) + "\n"

            yield json.dumps({"stage": "tables", "pct": 0, "msg": "Extracting tables..."}) + "\n"
            table_rows = extract_tables(parsed, collection_name)
            if visuals:
                table_rows += extract_visual_tables_to_sqlite(visuals, collection_name)
            yield json.dumps({"stage": "tables", "pct": 100, "msg": f"{table_rows} table rows indexed"}) + "\n"

            yield json.dumps({"stage": "indexing", "pct": 50, "msg": "Building search index..."}) + "\n"
            from retrieval.retriever import build_and_save_bm25
            build_and_save_bm25(collection)
            yield json.dumps({"stage": "done", "pct": 100, "msg": "Ready!", "collection": collection_name, "chunks": len(chunks), "visuals": len(visuals)}) + "\n"
        except Exception as e:
            yield json.dumps({"stage": "error", "pct": 0, "msg": str(e)}) + "\n"

    return StreamingResponse(progress_stream(), media_type="text/plain; charset=utf-8")


@app.post("/ask")
async def ask_question(req: QueryRequest):
    stream_gen, visual_sources = prepare_ask_stream(
        req.question, collection_name=req.collection, session_id=req.session_id
    )
    return StreamingResponse(
        stream_gen,
        media_type="text/plain; charset=utf-8",
        headers={"X-RAGitus-Visuals": json.dumps(visual_sources, ensure_ascii=True)},
    )


@app.get("/visual/{collection_name}/{image_filename}")
async def get_visual_image(collection_name: str, image_filename: str):
    safe_col = os.path.basename(collection_name)
    safe_img = os.path.basename(image_filename)
    abs_path = resolve_visual_abs_path(f"{safe_col}/{safe_img}")
    if not abs_path or not os.path.isfile(abs_path):
        raise HTTPException(404, "Visual image not found.")
    return FileResponse(abs_path, media_type="image/png")


@app.get("/visuals/{collection_name}")
async def list_collection_visuals(collection_name: str):
    safe_col = os.path.basename(collection_name)
    vis_dir = resolve_visual_abs_path(safe_col)
    if not vis_dir or not os.path.isdir(vis_dir):
        return {"collection": safe_col, "visuals": []}
    files = sorted(f for f in os.listdir(vis_dir) if f.lower().endswith(".png"))
    return {
        "collection": safe_col,
        "visuals": [{"collection": safe_col, "filename": f} for f in files],
    }


@app.get("/documents")
async def list_documents():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return {"documents": [c.name for c in client.list_collections()]}


@app.delete("/document/{collection_name}")
async def delete_document(
    collection_name: str,
    x_admin_token: Optional[str] = Header(default=None),
):
    expected_token = os.getenv("ADMIN_TOKEN", "").strip()
    if expected_token and not hmac.compare_digest(x_admin_token or "", expected_token):
        raise HTTPException(403, "Admin token required to delete documents.")

    import sqlite3
    from ingestion.table_extractor import DB_PATH

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # 1 — Delete ChromaDB collection
    try:
        client.delete_collection(collection_name)
    except Exception:
        raise HTTPException(404, f"Collection '{collection_name}' not found.")

    # 2 — Delete SQLite table rows
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DELETE FROM financial_data WHERE collection_name = ?", (collection_name,))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"SQLite cleanup warning: {e}")

    # 3 — Delete BM25 cache
    from retrieval.retriever import get_bm25_path
    bm25_path = get_bm25_path(collection_name)
    if os.path.exists(bm25_path):
        os.remove(bm25_path)

    # 4 — Delete uploaded file, cache files, and extracted visual crops
    matched_pdf_path = None
    for f in os.listdir(PDF_DIR):
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS and sanitize_collection_name(f) == collection_name:
            pdf_path = os.path.join(PDF_DIR, f)
            matched_pdf_path = pdf_path
            cache_path = pdf_path + ".cache.json"
            if os.path.exists(pdf_path):
                os.remove(pdf_path)
            if os.path.exists(cache_path):
                os.remove(cache_path)
            break

    delete_collection_visuals(collection_name, pdf_path=matched_pdf_path)

    return {"deleted": collection_name, "cleaned": ["chromadb", "sqlite", "bm25", "pdf", "cache", "visuals"]}


@app.post("/reset_memory")
async def reset_memory(req: Optional[ResetRequest] = None):
    from llm.generator import clear_history
    sid = req.session_id if req else "default"
    clear_history(sid)
    return {"status": "memory cleared", "session_id": sid}