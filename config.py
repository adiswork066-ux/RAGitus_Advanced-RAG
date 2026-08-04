import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "data", "pdfs")
CHROMA_DIR = os.path.join(BASE_DIR, "vectorstore", "chroma_db")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Chunking
CHUNK_SIZE = 1024    
CHUNK_OVERLAP = 128     

# Retrieval
DENSE_TOP_K = 30         
SPARSE_TOP_K = 30         
RERANK_TOP_K = 8          

# Memory
MEMORY_WINDOW = 6         

# Models (Ollama)
EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "llama3.2:3b"

# Streaming
STREAM = True