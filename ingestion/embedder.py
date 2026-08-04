import sys, os
sys.path.insert(0, r"C:\advanced-rag")

import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm
from config import CHROMA_DIR, EMBED_MODEL

def get_collection(name: str = "documents"):
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    ef = embedding_functions.OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name=EMBED_MODEL
    )
    return client.get_or_create_collection(name, embedding_function=ef,
                                           metadata={"hnsw:space": "cosine"})

def embed_and_store(chunks: list[dict], collection_name: str = "documents") -> int:
    collection = get_collection(collection_name)
    existing_ids = set(collection.get(include=[])["ids"])
    new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]

    if not new_chunks:
        print("All chunks already indexed.")
        return 0

    for i in tqdm(range(0, len(new_chunks), 10), desc="Embedding"):
        batch = new_chunks[i:i+10]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[{k: v for k, v in c.items() if k not in ("chunk_id", "text")} for c in batch]
        )
    return len(new_chunks)