# RAGitus — Multimodal & Hybrid Advanced RAG System

A production-grade Retrieval-Augmented Generation (RAG) platform for financial filings, research papers, and technical PDFs. Combines **hybrid dense + sparse retrieval**, **FlashRank CRAG reranking**, **SQLite structured table querying**, and a **Multimodal Visual RAG** pipeline for charts, diagrams, figures, and equations — containerized with multi-stage Docker, deployed on Kubernetes (`kind`), and gated via Kaniko + Trivy CI/CD.

> **Branches:** [`devops-setup`](../../tree/devops-setup) contains the complete Multimodal Visual RAG, editorial UI, Docker, Kubernetes, Trivy hardening, and GitLab CI/CD codebase. [`main`](../../tree/main) holds the original Python baseline with this README synced for reference.

---

## Architecture

```text
PDF Upload (POST /upload, streaming JSON progress)
  ├──► Page-Aware Text & Table Parsing (PyMuPDF4LLM [Page N] + Tesseract OCR fallback + parse cache)
  │      ├──► Semantic Chunking + Whole-Table Caption Chunks + Metadata Extraction ──► ChromaDB (mxbai-embed-large) + BM25
  │      └──► SQLite Table Extraction (year normalization, Change%, Table N labels) ──► tables.db
  └──► Visual Extraction (220 DPI embedded images + vector figure/diagram clustering)
         └──► OpenRouter VLM Fallback Chain + Tesseract OCR Fallback + Deterministic Stats ──► Visual Chunks + Chart Rows in SQLite

User Query (POST /ask, UTF-8 streaming)
  ├──► Selective Follow-up Query Rewrite (skips extra LLM call when self-contained)
  ├──► Rule-Based Classifier (structured / unstructured / hybrid — Table N & visual routing)
  ├──► Parallel Retrieval:
  │      ├──► SQLite Lookup (Layer-0 explicit Table N + year/metric matching)
  │      └──► Batch Dense (ChromaDB) + BM25 (1.55x table boost) + Conditional HyDE ──► RRF ──► FlashRank CRAG + Targeted Table/Visual Injection
  └──► Grounded Generation:
         ├──► OpenRouter VLM Stream (when matched figure/chart/diagram images exist, with cooldown circuit-breaker)
         └──► Groq Stream Fallback / Hybrid Text (openai/gpt-oss-120b → qwen/qwen3.8-27b → openai/gpt-oss-20b)
```

---

## Key Features

### Multimodal Visual RAG
- **Automatic chart, diagram & figure detection:** Extracts embedded images and clustered vector drawings (plots, flowcharts, schematics) via PyMuPDF (`VISUAL_DPI=220`, capped at `MAX_VISUALS_PER_DOC=24`).
- **Resilient VLM + OCR analysis:** Calls OpenRouter free-tier VLM models (`nvidia/nemotron-3.5-super-vl:free` with fallback chain) using concurrent workers (`VLM_WORKERS=4`), automatic OCR fallback, and a 900s cooldown circuit-breaker on daily `429` limits.
- **Deterministic visual stats & proof gallery:** Computes `min`, `max`, `sum`, `mean`, and period deltas from extracted chart tables, appends chart data rows to SQLite without overwriting PDF tables, and renders referenced PNG crops directly below AI answers.

### Hybrid Retrieval & Table Precision
- **Page-preserving parsing & table protection:** Prefixes parsed pages with `[Page N]` and keeps `Table | Exhibit | Schedule` captions attached inside protected table chunks (`extract_table_chunks`).
- **Direct `Table N` routing:** Routes `Table N` queries to `hybrid`, prioritizes exact `Table N` rows in SQLite (`Layer 0`), boosts table chunks (`1.55x`) in BM25, skips redundant HyDE calls, and injects matched table chunks ahead of general prose.
- **Hybrid + CRAG pipeline:** Combines batched dense search (ChromaDB + Ollama `mxbai-embed-large`), sparse BM25 (`rank_bm25`), Reciprocal Rank Fusion (RRF), and FlashRank cross-encoder reranking (`ms-marco-TinyBERT-L-2-v2`).

### Minimalist AI-Agent UI
- **Editorial typography & themes:** Styled with `Space Grotesk`, `Plus Jakarta Sans`, `Source Serif 4` callouts, and `JetBrains Mono` metric badges across dark and light modes, with emoji stripping and citation pills.
- **Structured output inspection:** Renders auto-extracted KPI highlight chips, expandable interactive tables with CSV export, Markdown copy drawer, live multi-stage ingestion progress bar, and referenced figure previews.
- **Clean workspace rail:** Pinned left sidebar (`Chat`, `Docs`, `History`, `Prompts`, `Analytics`, `Settings`, `Help`), document switcher, popover PDF upload, `New chat`, and `Reset memory`.

### DevSecOps, Containers & Kubernetes
- **Multi-stage Docker build:** `python:3.14.5-slim` builder + runtime image running as non-root `uid=10001` (`appuser`) with `tesseract-ocr` and container `HEALTHCHECK`.
- **Hardened Kubernetes (`k8s/`):** Deploys `ragitus-api` and `ragitus-ui` on `kind` with `readOnlyRootFilesystem: true`, `runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`, `seccompProfile: RuntimeDefault`, liveness/readiness probes, resource limits, `ConfigMap`, `Secret`, and a `5Gi` `PersistentVolumeClaim`.
- **GitLab CI/CD & Trivy gates (`.gitlab-ci.yml`):** Three-stage pipeline (`test` → `build` via Kaniko → `trivy_scan`) enforcing `0` `HIGH`/`CRITICAL` fixable vulnerabilities (`trivy image`, `trivy fs`) and `0` config misconfigurations (`trivy config`).
- **One-command Windows deployment (`deploy.ps1`):** Automates `docker build`, `kind load`, `kubectl set image` + `rollout status`, unused image cleanup, and `kubectl port-forward`.

---

## Verification & Evaluation

### Smoke Test Suite (`tests/test_smoke.py`)
```bash
python -m unittest discover -s tests -v
```
Covers `9` automated checks: collection name sanitization, `/health` dependencies, non-PDF upload rejection, UTF-8 streaming charset, visual query classification & deterministic chart analytics, Docker dependency pins, visual path-traversal protection, synthetic PDF vector chart extraction, and `Table N` page/chunking + SQLite table preservation.

### Apple Inc. Form 10-K (FY2025) Baseline (`evaluation/ragas_eval.py`)
12-question baseline covering direct financial figures, metadata, and out-of-scope edge cases:

| Metric | Score |
|---|---|
| Faithfulness | 0.750 |
| Answer Relevancy | **0.958** |
| Context Recall | 0.725 |
| Context Precision | 0.658 |
| **Overall** | **0.773** |

*Note: Treat as a single-run baseline for regression comparison (4/59 judge calls hit fallback scoring in `evaluation/eval_results.json`).*

**Current limitations:**
- Rotated or multi-row merged headers in dense academic PDFs (e.g., sideways row spans) can split labels during OCR-assisted table extraction.
- Cross-table multi-step arithmetic (e.g., derived ratios across separate statements) remains approximate when not explicitly tabulated.

---

## Tech Stack

| Component | Technology |
|---|---|
| PDF & Visual Extraction | PyMuPDF (`fitz`), PyMuPDF4LLM, Tesseract OCR, Pillow |
| Chunking & Reranking | LangChain `RecursiveCharacterTextSplitter`, FlashRank (`ms-marco-TinyBERT-L-2-v2`) |
| Embeddings & Vector DB | Ollama (`mxbai-embed-large`), ChromaDB |
| Sparse & Structured Data | BM25 (`rank-bm25`), SQLite (`tables.db`) |
| LLMs & VLMs | Groq (`openai/gpt-oss-120b` + failover), OpenRouter Free VLM Chain |
| Backend & Frontend | FastAPI + Uvicorn, Streamlit |
| Containers & Orchestration | Docker (multi-stage), Docker Compose, Kubernetes (`kind`) |
| CI/CD & Security | GitLab CI, Kaniko (`v1.23.2-debug`), Trivy (`0.77.0` / `0.58.2`) |

---

## Project Structure

```text
advanced-rag/
├── config.py                    # Central chunking, retrieval, Ollama & Visual RAG settings
├── requirements.txt             # Full local dev/eval dependencies (includes docling & ragas)
├── requirements.docker.txt      # Lean pinned runtime dependencies for container builds
├── Dockerfile                   # Multi-stage hardened python:3.14.5-slim image (uid 10001)
├── docker-compose.yml           # Local API + UI stack with persistent volumes
├── deploy.ps1                   # PowerShell build → Kind load → rollout → cleanup → port-forward
├── .gitlab-ci.yml               # GitLab CI pipeline: test → kaniko build → trivy_scan
├── .trivyignore                 # Documented upstream unfixable CVE & SBOM exceptions
├── DEVOPS_STATUS.md             # Phase-by-phase DevSecOps build, scan & K8s evidence log
├── api/
│   └── main.py                  # FastAPI streaming upload/ask, visual gallery & doc management
├── ingestion/
│   ├── parser.py                # Page-aware [Page N] PyMuPDF4LLM + Tesseract OCR + cache
│   ├── chunker.py               # Semantic chunks, protected whole-table chunks & metadata
│   ├── embedder.py              # ChromaDB batched embedding storage
│   ├── table_extractor.py       # SQLite extraction, year normalization & Layer-0 Table N lookup
│   └── visual_extractor.py      # Vector/embedded figure crops, VLM+OCR analysis & chart stats
├── retrieval/
│   ├── retriever.py             # Hybrid search, conditional HyDE, BM25 table boost, RRF, FlashRank CRAG
│   └── crag.py                  # Corrective RAG scoring helpers
├── llm/
│   ├── classifier.py            # Rule-based structured / unstructured / hybrid + visual routing
│   ├── generator.py             # Context assembly, Groq multi-model failover & VLM streaming
│   └── vlm_client.py            # OpenRouter multimodal VLM client + 429 cooldown logic
├── ui/
│   └── app.py                   # Minimalist editorial Streamlit agent UI
├── evaluation/
│   ├── ragas_eval.py            # Custom LLM-as-judge evaluation harness
│   └── eval_results.json        # Baseline per-question evaluation results
├── k8s/                         # Hardened Namespace, ConfigMap, PVC, Deployments & Services
└── tests/
    └── test_smoke.py            # Automated API, visual extraction & table-retrieval smoke tests
```

---

## Setup & Deployment

### Prerequisites
- [Ollama](https://ollama.com/) running locally with `mxbai-embed-large` pulled (`ollama pull mxbai-embed-large`)
- Groq API key (`GROQ_API_KEY`) and optional OpenRouter API key (`OPENROUTER_API_KEY` for Visual RAG VLM analysis)
- For local Python: Python 3.14+ and Tesseract OCR installed
- For containers / K8s: Docker Desktop (`kind` + `kubectl` for Kubernetes)

### 1. Clone & Configure Environment
```bash
git clone https://github.com/adiswork066-ux/RAGitus_Advanced-RAG.git
cd RAGitus_Advanced-RAG
git checkout devops-setup
```

Create `.env` (never committed):
```env
GROQ_API_KEY=your_groq_key_here
OPENROUTER_API_KEY=your_openrouter_key_here
```

### Option A — Local Python
```bash
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
streamlit run ui/app.py
```

### Option B — Docker Compose
```bash
docker compose up -d --build
```
UI runs at `http://localhost:8501` and API at `http://localhost:8000` (override ports with `API_HOST_PORT` / `UI_HOST_PORT`).

### Option C — Local Kubernetes (`kind`)
First-time cluster setup:
```powershell
kind create cluster --name ragitus
kubectl apply -f k8s/namespace.yaml
kubectl -n ragitus create secret generic ragitus-secret --from-env-file=.env
kubectl apply -f k8s/
```
Iterative build, load, rollout, old-tag cleanup, and port-forward in PowerShell:
```powershell
.\deploy.ps1 -Tag v6
```
Useful flags: `-UiOnly`, `-ApiOnly`, `-NoPortForward`, `-KeepOldImages`. Open `http://localhost:8501`.

---

## Configuration

Core defaults in [config.py](config.py):

```python
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128
DENSE_TOP_K = 30
SPARSE_TOP_K = 30
RERANK_TOP_K = 8
MEMORY_WINDOW = 6
EMBED_MODEL = "mxbai-embed-large"
ENABLE_VISUAL_RAG = True
VISUAL_DPI = 220
MAX_VISUALS_PER_DOC = 24
VLM_WORKERS = 4
VLM_MODEL = "nvidia/nemotron-3.5-super-vl:free"
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness + ChromaDB, Groq, OpenRouter, Visual RAG & Ollama status |
| `POST` | `/upload` | Upload & ingest a PDF with live streaming JSON progress |
| `POST` | `/ask` | Ask a question (`text/plain; charset=utf-8` stream + `X-RAGitus-Visuals` header) |
| `GET` | `/documents` | List indexed document collections |
| `GET` | `/visuals/{collection_name}` | List extracted PNG crops for a collection |
| `GET` | `/visual/{collection_name}/{image_filename}` | Serve an extracted chart/figure image safely |
| `DELETE` | `/document/{collection_name}` | Remove ChromaDB collection, SQLite rows, BM25 cache, PDF & visuals |
| `POST` | `/reset_memory` | Clear backend sliding-window conversation history |

---

## Built By

**Aditya Chotalia** — Final Year B.Tech (IoT / CSE)  
[LinkedIn](https://www.linkedin.com/in/aditya-chotalia-6a5bbb284) · [GitHub](https://github.com/adiswork066-ux) · adichotalia@gmail.com
