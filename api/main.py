import sys, os
sys.path.insert(0, r"C:\advanced-rag")

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import shutil, json, chromadb
from ingestion.table_extractor import extract_tables

from ingestion.parser import parse_pdf_cached
from ingestion.chunker import chunk_document
from ingestion.embedder import embed_and_store, get_collection
from llm.generator import ask
from config import PDF_DIR, CHROMA_DIR

app = FastAPI(title="Advanced RAG API")

class QueryRequest(BaseModel):
    question: str
    collection: str = "documents"

class QueryResponse(BaseModel):
    answer: str
    collection: str


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files allowed.")

    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(400, "File too large. Max 50MB.")

    safe_filename = os.path.basename(file.filename)
    save_path = os.path.join(PDF_DIR, safe_filename)

    with open(save_path, "wb") as f:
        f.write(contents)

    collection_name = safe_filename.replace(".pdf", "").replace(" ", "_").lower().strip("_-")
    if not collection_name[0].isalnum():
        collection_name = "doc_" + collection_name

    # Duplicate check flag
    existing = [c.name for c in chromadb.PersistentClient(path=CHROMA_DIR).list_collections()]
    already_exists = collection_name in existing

    def progress_stream():
        if already_exists:
            yield json.dumps({"stage": "done", "pct": 100, "msg": "Already indexed!", "collection": collection_name, "chunks": 0}) + "\n"
            return

        # Step 1 — Parse
        yield json.dumps({"stage": "parsing", "pct": 0, "msg": "Parsing PDF..."}) + "\n"
        try:
            parsed = parse_pdf_cached(save_path)
        except ValueError as e:
            yield json.dumps({"stage": "error", "pct": 0, "msg": str(e)}) + "\n"
            return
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
    bm25_path = os.path.join("retrieval", f"bm25_{collection_name}.pkl")
    if os.path.exists(bm25_path):
        os.remove(bm25_path)

    # 4 — Delete PDF and cache files
    for f in os.listdir(PDF_DIR):
        # match by collection name pattern
        clean = f.replace(".pdf", "").replace(" ", "_").lower().strip("_-")
        if not clean or not clean[0].isalnum():
            clean = "doc_" + clean
        if clean == collection_name:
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