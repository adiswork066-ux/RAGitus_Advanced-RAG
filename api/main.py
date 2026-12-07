import sys, os
sys.path.insert(0, r"C:\advanced-rag")

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import re, shutil, json, chromadb, requests
from ingestion.table_extractor import extract_tables

from ingestion.parser import parse_pdf_cached
from ingestion.chunker import chunk_document
from ingestion.embedder import embed_and_store, get_collection
from llm.generator import ask
from config import PDF_DIR, CHROMA_DIR, OLLAMA_URL

app = FastAPI(title="Advanced RAG API")

class QueryRequest(BaseModel):
    question: str
    collection: str = "documents"

class QueryResponse(BaseModel):
    answer: str
    collection: str


def sanitize_collection_name(filename: str) -> str:
    """Convert a PDF filename into a valid ChromaDB collection name."""
    name = os.path.basename(filename)
    if name.lower().endswith(".pdf"):
        name = name[:-4]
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
            "ollama": ollama_ok,
        },
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not (file.filename and file.filename.lower().endswith(".pdf")):
        raise HTTPException(400, "Only PDF files allowed.")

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
            # Step 1 — Parse
            yield json.dumps({"stage": "parsing", "pct": 0, "msg": "Parsing PDF..."}) + "\n"
            parsed = parse_pdf_cached(save_path)
            yield json.dumps({"stage": "parsing", "pct": 100, "msg": "Parsing complete"}) + "\n"

            yield json.dumps({"stage": "chunking", "pct": 0, "msg": "Chunking document..."}) + "\n"
            chunks = chunk_document(parsed)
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
            yield json.dumps({"stage": "tables", "pct": 100, "msg": f"{table_rows} table rows indexed"}) + "\n"

            yield json.dumps({"stage": "indexing", "pct": 50, "msg": "Building search index..."}) + "\n"
            from retrieval.retriever import build_and_save_bm25
            build_and_save_bm25(collection)
            yield json.dumps({"stage": "done", "pct": 100, "msg": "Ready!", "collection": collection_name, "chunks": len(chunks)}) + "\n"
        except Exception as e:
            yield json.dumps({"stage": "error", "pct": 0, "msg": str(e)}) + "\n"

    return StreamingResponse(progress_stream(), media_type="text/plain")


@app.post("/ask")
async def ask_question(req: QueryRequest):
    def stream_response():
        from llm.generator import ask_streaming
        for token in ask_streaming(req.question, collection_name=req.collection):
            yield token

    return StreamingResponse(stream_response(), media_type="text/plain")


@app.get("/documents")
async def list_documents():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return {"documents": [c.name for c in client.list_collections()]}


@app.delete("/document/{collection_name}")
async def delete_document(collection_name: str):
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

    # 4 — Delete PDF and cache files
    for f in os.listdir(PDF_DIR):
        if f.lower().endswith(".pdf") and sanitize_collection_name(f) == collection_name:
            pdf_path = os.path.join(PDF_DIR, f)
            cache_path = pdf_path + ".cache.json"
            if os.path.exists(pdf_path):
                os.remove(pdf_path)
            if os.path.exists(cache_path):
                os.remove(cache_path)
            break

    return {"deleted": collection_name, "cleaned": ["chromadb", "sqlite", "bm25", "pdf", "cache"]}


@app.post("/reset_memory")
async def reset_memory():
    from llm.generator import history
    history.clear()
    return {"status": "memory cleared"}