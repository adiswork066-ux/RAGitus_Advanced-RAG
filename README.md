# RAGitus — Advanced RAG System

A production-grade Retrieval-Augmented Generation system for intelligent document Q&A. Built from scratch with a hybrid retrieval pipeline, structured data extraction, and multi-model LLM support.

---

## Demo

**Upload any PDF → Ask questions → Get grounded, accurate answers**

Supports financial reports, legal documents, research papers, and any text-based PDF.

---

## Architecture

```
PDF Upload
    ↓
Smart Parsing (PyMuPDF4LLM + Tesseract OCR fallback)
    ↓
Semantic Chunking + Metadata Extraction
    ↓
Dual Indexing:
├── ChromaDB (dense vector embeddings via mxbai-embed-large)
├── BM25 (sparse keyword index)
└── SQLite (structured table extraction with year normalization)
    ↓
Query Processing:
├── Rule-based classifier (structured / unstructured / hybrid)
├── Query rewriting + expansion (single Groq call)
└── HyDE (Hypothetical Document Embeddings for short queries)
    ↓
Hybrid Retrieval:
├── Dense search (ChromaDB)
├── Sparse search (BM25)
├── Keyword fallback (financial terms)
├── Metadata injection (cover page, address, auditors)
└── Reciprocal Rank Fusion (RRF)
    ↓
Reranking (FlashRank cross-encoder) + CRAG scoring
    ↓
LLM Generation (Groq Llama 3.3 70B) with streaming
    ↓
Streamlit UI with conversation memory
```

---

## Key Features

**Retrieval**
- Hybrid dense + sparse search with RRF fusion
- HyDE (Hypothetical Document Embeddings) for improved retrieval on short/vague queries
- CRAG (Corrective RAG) — confidence scoring from FlashRank, warns LLM when context is weak
- Query expansion — generates 2-3 search variants per query, single API call
- Metadata-aware chunking — cover page, auditor, address always indexed separately

**Structured Data**
- Automatic table extraction to SQLite with year normalization
- Rule-based query classifier — routes financial questions directly to SQLite (zero LLM calls)
- Change% column injection for growth/decline questions
- Deduplication via UNIQUE constraint to prevent year-shifted duplicates

**Pipeline**
- PDF parsing with PyMuPDF4LLM (50x faster than Docling for text-layer PDFs)
- OCR fallback via Tesseract for scanned documents
- Parse caching — never re-parses the same PDF
- Sliding window conversation memory (6 turns, 6,000 char limit)
- Streaming responses token by token

**UI**
- Clean minimalist Streamlit interface with dark/light mode
- Live ingestion progress bar with percentage
- New chat / Reset memory / Document switcher
- Timestamps on every message
- Multi-document support with active document indicator

---

## Evaluation Results

Evaluated on Apple Inc. Form 10-K (FY2025), 12 questions covering direct financial figures, document metadata, and edge cases (e.g. correctly recognizing when a figure is not present in the filing).

| Metric | Score |
|---|---|
| Faithfulness | 0.750 |
| Answer Relevancy | **0.958** |
| Context Recall | 0.725 |
| Context Precision | 0.658 |
| **Overall** | **0.773** |

Evaluation methodology: custom LLM-as-judge harness (`evaluation/ragas_eval.py`), scoring faithfulness, answer relevancy, context recall, and context precision per question. Judge calls route through OpenRouter's free-tier auto-router first, with `openai/gpt-oss-120b:free` and `z-ai/glm-4.5-air:free` as secondary OpenRouter models if the router is unavailable, and Groq as a last-resort backstop if OpenRouter is fully exhausted. 4/59 judge calls fell back to a placeholder score during this run (6.8%) — see `eval_results.json` for which questions/metrics these affected.

**Note:** scores are a single run on a small (12-question), non-difficulty-stratified test set — treat as a regression baseline for comparing future pipeline changes, not as an absolute quality benchmark.

**Known limitations:**
- Complex multi-step calculations requiring cross-table data (e.g. operating margin) may produce approximate results
- Charts, diagrams, and image-embedded text are not extracted
- Multi-row merged table headers may cause year assignment errors on some PDFs

---

## Tech Stack

| Component | Technology |
|---|---|
| PDF Parsing | PyMuPDF4LLM, Tesseract OCR |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | mxbai-embed-large via Ollama |
| Vector Store | ChromaDB (cosine similarity) |
| Sparse Search | BM25 (rank-bm25) |
| Reranking | FlashRank cross-encoder |
| Table Extraction | Custom SQLite pipeline |
| LLM | Groq Llama 3.3 70B |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Logging | Loguru |

---

## Project Structure

```
advanced-rag/
├── ingestion/
│   ├── parser.py          # PDF parsing with OCR fallback + caching
│   ├── chunker.py         # Semantic chunking + metadata extraction
│   ├── embedder.py        # ChromaDB embedding + storage
│   └── table_extractor.py # SQLite table extraction + querying
├── retrieval/
│   └── retriever.py       # Hybrid search + HyDE + CRAG + RRF
├── llm/
│   ├── classifier.py      # Rule-based query classifier
│   └── generator.py       # Context builder + streaming generator
├── api/
│   └── main.py            # FastAPI endpoints
├── ui/
│   └── app.py             # Streamlit interface
├── evaluation/
│   ├── ragas_eval.py      # Custom LLM-as-judge evaluation harness
│   └── eval_results.json  # Full per-question evaluation results
├── vectorstore/
│   ├── chroma_db/         # ChromaDB persistent storage
│   └── tables.db          # SQLite structured data
├── data/pdfs/             # PDF storage + parse cache
├── logs/                  # Loguru logs per component
└── config.py              # Central configuration
```

---

## Setup

**Prerequisites**
- Python 3.14
- Ollama (for embeddings)
- Tesseract OCR

**1. Clone and install**
```bash
git clone https://github.com/adiswork066-ux/RAGitus---Advance-RAG.git
cd RAGitus---Advance-RAG
pip install -r requirements.txt
```

**2. Pull embedding model**
```bash
ollama pull mxbai-embed-large
```

**3. Set environment variables**
```bash
# .env
GROQ_API_KEY=your_groq_key_here
OPENROUTER_API_KEY=your_openrouter_key_here
```

**4. Start the API**
```bash
uvicorn api.main:app --reload --port 8000
```

**5. Start the UI**
```bash
streamlit run ui/app.py
```

**6. Upload a PDF and start asking questions**

---

## Configuration

All settings in `config.py`:

```python
CHUNK_SIZE = 1024          # characters per chunk
CHUNK_OVERLAP = 128        # overlap between chunks
DENSE_TOP_K = 30           # dense search candidates
SPARSE_TOP_K = 30          # BM25 search candidates
RERANK_TOP_K = 8           # chunks passed to LLM after reranking
MEMORY_WINDOW = 6          # conversation turns to keep
EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "llama-3.3-70b-versatile"
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/upload` | Upload and ingest a PDF (streaming progress) |
| POST | `/ask` | Ask a question (streaming response) |
| GET | `/documents` | List indexed documents |
| DELETE | `/document/{name}` | Delete document and all associated data |
| POST | `/reset_memory` | Clear conversation memory |

---

## What it can answer

**Works well:**
- Direct financial figures (revenue, profit, EPS, tax)
- Geographic segment performance and growth rates
- Document metadata (address, auditors, exchange listing)
- Product/service lists and descriptions
- Risk factors and business overview
- Year-over-year comparisons

**Known gaps:**
- Charts and graphs (image content not extracted)
- Unit sales figures (not reported in financial filings)
- Real-time data (stock price, current events)
- Cross-table multi-step calculations (approximate)

---

## Built by

Aditya Chotalia — Final year B.Tech (IoT/CSE)
[LinkedIn](https://www.linkedin.com/in/aditya-chotalia-6a5bbb284) · [GitHub](https://github.com/adiswork066-ux) · adichotalia@gmail.com
