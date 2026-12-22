import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "data", "pdfs")
VISUAL_DIR = os.path.join(BASE_DIR, "data", "visuals")
CHROMA_DIR = os.path.join(BASE_DIR, "vectorstore", "chroma_db")
LOG_DIR = os.path.join(BASE_DIR, "logs")

for _d in (PDF_DIR, VISUAL_DIR, CHROMA_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

# Chunking
CHUNK_SIZE = 1024    
CHUNK_OVERLAP = 128     

# Retrieval
DENSE_TOP_K = 30         
SPARSE_TOP_K = 30         
RERANK_TOP_K = 8          

# Memory
MEMORY_WINDOW = 6         

# Models (Ollama locally; set EMBED_PROVIDER=local_onnx on cloud VMs without GPU)
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama").strip().lower()
EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "llama3.2:3b"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/embeddings")

# Streaming
STREAM = True

# Multimodal Visual RAG (Charts, Diagrams, Figures, Images)
ENABLE_VISUAL_RAG = os.getenv("ENABLE_VISUAL_RAG", "true").lower() in ("1", "true", "yes")
VISUAL_DPI = int(os.getenv("VISUAL_DPI", "220"))
MAX_VISUALS_PER_DOC = int(os.getenv("MAX_VISUALS_PER_DOC", "24"))
VLM_WORKERS = int(os.getenv("VLM_WORKERS", "4"))
OPENROUTER_API_URL = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
VLM_MODEL = os.getenv("VLM_MODEL", "nvidia/nemotron-3.5-super-vl:free")
VLM_FALLBACK_MODELS = [
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-26b-a4b-it:free",
    "openrouter/free",
]