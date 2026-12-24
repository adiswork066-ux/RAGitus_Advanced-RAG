# RAGitus — Multimodal & Hybrid RAG System

Retrieval-Augmented Generation (RAG) system for financial filings, research papers, spreadsheets, and technical documents. Combines hybrid dense + sparse retrieval, FlashRank CRAG reranking, SQLite structured table queries, and a Multimodal Visual RAG pipeline for charts, diagrams, figures, and equations — containerized with Docker, scanned with Trivy, automated via GitHub Actions + AWS SSM, and provisioned with Terraform.

> **Branches:** [`devops-setup`](../../tree/devops-setup) holds the current Multimodal Visual RAG, Streamlit UI, Docker/Caddy AWS stack, GitHub Actions CI/CD, Terraform IaC, Trivy hardening, and Kubernetes manifests. [`main`](../../tree/main) keeps the original Python baseline.

---

## Architecture

```text
Document Upload (POST /upload — PDF, DOCX, XLSX, CSV, TXT, MD, JSON, Images; streaming JSON progress)
  ├──► Page-Aware Text & Table Parsing (PyMuPDF4LLM [Page N] + Tesseract OCR fallback + parse cache)
  │      ├──► Semantic Chunking + Whole-Table Caption Chunks + Metadata Extraction ──► ChromaDB + BM25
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

## Key Capabilities

### Multimodal Visual RAG
- **Chart, diagram & figure detection:** Extracts embedded images and clustered vector drawings (plots, flowcharts, schematics) via PyMuPDF (`VISUAL_DPI=220`, capped at `MAX_VISUALS_PER_DOC=24`).
- **VLM + OCR fallback:** Calls OpenRouter free-tier VLM models (`nvidia/nemotron-3.5-super-vl:free` with fallback chain) using concurrent workers (`VLM_WORKERS=4`), automatic Tesseract OCR fallback, and a 900s cooldown circuit-breaker on daily `429` limits.
- **Deterministic visual stats & proof gallery:** Computes `min`, `max`, `sum`, `mean`, and period deltas from extracted chart tables, appends chart data rows to SQLite without overwriting PDF tables, and renders referenced PNG crops directly below AI answers.

### Multi-Format Parsing & Hybrid Table Retrieval
- **Multi-format ingestion:** Supports `.pdf`, `.docx`, `.xlsx`, `.xlsm`, `.csv`, `.txt`, `.md`/`.markdown`, `.json`, and `.png`/`.jpg`/`.jpeg`/`.webp` uploads.
- **Page-preserving parsing & table protection:** Prefixes parsed pages with `[Page N]` and keeps `Table | Exhibit | Schedule` captions attached inside protected table chunks (`extract_table_chunks`).
- **Direct `Table N` routing:** Routes `Table N` queries to `hybrid`, prioritizes exact `Table N` rows in SQLite (`Layer 0`), boosts table chunks (`1.55x`) in BM25, skips redundant HyDE calls, and injects matched table chunks ahead of general prose.
- **Configurable embeddings & FlashRank CRAG:** Runs Ollama `mxbai-embed-large` locally or ONNX MiniLM CPU embeddings (`EMBED_PROVIDER=local_onnx`) on cloud VMs, fused with BM25 (`rank_bm25`) via RRF and FlashRank cross-encoder reranking (`ms-marco-TinyBERT-L-2-v2`).

### Cloud, DevSecOps & IaC
- **Hardened container build (`Dockerfile`):** Multi-stage `python:3.14.5-slim` image running as non-root `uid=10001` (`appuser`) with `tesseract-ocr` and container `HEALTHCHECK`.
- **AWS Compose stack (`docker-compose.aws.yml` + `Caddyfile`):** Runs `ragitus-api`, `ragitus-ui`, and `caddy:2.9-alpine` reverse proxy with automatic HTTPS (`DOMAIN_NAME`), persistent Docker volumes, and `ADMIN_TOKEN` bearer authentication on admin/delete actions.
- **GitHub Actions CI/CD (`.github/workflows/deploy-aws.yml`):**
  1. `test`: `py_compile`, `unittest discover -s tests -v`, `terraform init -backend=false` & `terraform validate`
  2. `build-scan-deploy`: Docker build -> Trivy IaC/filesystem/image scans (`HIGH`/`CRITICAL`, `--exit-code 1`) -> Amazon ECR push -> zero-SSH EC2 deploy via AWS SSM (`aws ssm send-command`)
- **Terraform IaC (`terraform/`):** Provisions private Amazon ECR repository, encrypted S3 backup bucket, least-privilege EC2 IAM role, VPC/subnet/security group, and EC2 host with IMDSv2 (`HttpTokens: required`).
- **Local Kubernetes (`k8s/` & `deploy.ps1`):** `kind` manifests with `readOnlyRootFilesystem: true`, `runAsNonRoot: true`, `capabilities.drop: [ALL]`, resource limits, probes, `ConfigMap`, `Secret`, and a `5Gi` `PVC`, plus `.gitlab-ci.yml` for GitLab/Kaniko environments.

---

## Verification & Evaluation

### Automated Smoke & Unit Tests (`tests/test_smoke.py`)
```bash
python -m unittest discover -s tests -v
```
Covers `13` checks: collection name sanitization, `/health` dependencies, unsupported file rejection, UTF-8 streaming charset, visual query classification & deterministic chart analytics, Docker dependency pins, visual path-traversal protection, synthetic PDF vector chart extraction, `Table N` page/chunking + SQLite table preservation, per-session memory & `ADMIN_TOKEN` delete guard, multi-format parsing (`.docx`/`.xlsx`/`.csv`/`.txt`/`.png`), `EMBED_PROVIDER` switching, and text-only vs. visual VLM budget routing.

### Apple Inc. Form 10-K (FY2025) Baseline (`evaluation/ragas_eval.py`)
12-question baseline covering direct financial figures, metadata, and out-of-scope edge cases:

| Metric | Score |
|---|---|
| Faithfulness | 0.750 |
| Answer Relevancy | **0.958** |
| Context Recall | 0.725 |
| Context Precision | 0.658 |
| **Overall** | **0.773** |

*Note: Single-run baseline for regression comparison (4/59 judge calls hit fallback scoring in `evaluation/eval_results.json`).*

---

## Tech Stack

| Component | Technology |
|---|---|
| Document & Visual Extraction | PyMuPDF (`fitz`), PyMuPDF4LLM, Tesseract OCR, Pillow, `python-docx`, `openpyxl` |
| Chunking & Reranking | LangChain `RecursiveCharacterTextSplitter`, FlashRank (`ms-marco-TinyBERT-L-2-v2`) |
| Embeddings & Vector DB | Ollama (`mxbai-embed-large`) / ONNX MiniLM (`local_onnx`), ChromaDB |
| Sparse & Structured Data | BM25 (`rank-bm25`), SQLite (`tables.db`) |
| LLMs & VLMs | Groq (`openai/gpt-oss-120b` + failover), OpenRouter Free VLM Chain |
| Backend & Frontend | FastAPI + Uvicorn, Streamlit |
| Containers, Proxy & Cloud | Docker, Docker Compose, Caddy `2.9`, Kubernetes (`kind`), AWS (EC2, ECR, S3, SSM, IAM) |
| IaC, CI/CD & Security | Terraform, GitHub Actions, GitLab CI, Trivy |

---

## Project Structure

```text
advanced-rag/
├── config.py                    # Central chunking, retrieval, embedding & Visual RAG settings
├── requirements.txt             # Full local dev/eval dependencies (includes docling & ragas)
├── requirements.docker.txt      # Lean pinned runtime dependencies for container builds
├── Dockerfile                   # Multi-stage hardened python:3.14.5-slim image (uid 10001)
├── docker-compose.yml           # Local API + UI stack with persistent volumes
├── docker-compose.aws.yml       # AWS API + UI + Caddy automatic HTTPS stack
├── Caddyfile                    # Caddy reverse proxy configuration for DOMAIN_NAME
├── deploy.ps1                   # PowerShell build → Kind load → rollout → cleanup → port-forward
├── .github/workflows/           # GitHub Actions: tests, Terraform validate, Trivy, ECR, SSM deploy
├── .gitlab-ci.yml               # GitLab CI pipeline: test → kaniko build → trivy_scan
├── .trivyignore                 # Documented upstream unfixable CVE exceptions
├── terraform/                   # AWS ECR, S3, IAM, VPC/SG, EC2 Terraform definitions
├── k8s/                         # Hardened Namespace, ConfigMap, PVC, Deployments & Services
├── api/
│   └── main.py                  # FastAPI streaming upload/ask, visual gallery & doc management
├── ingestion/
│   ├── parser.py                # Multi-format & page-aware [Page N] parsing + Tesseract OCR
│   ├── chunker.py               # Semantic chunks, protected whole-table chunks & metadata
│   ├── embedder.py              # ChromaDB embedding storage (Ollama / ONNX)
│   ├── table_extractor.py       # SQLite extraction, year normalization & Layer-0 Table N lookup
│   └── visual_extractor.py      # Vector/embedded figure crops, VLM+OCR analysis & chart stats
├── retrieval/
│   └── retriever.py             # Hybrid search, conditional HyDE, BM25 table boost, RRF, FlashRank CRAG
├── llm/
│   ├── classifier.py            # Rule-based structured / unstructured / hybrid + visual routing
│   ├── generator.py             # Context assembly, Groq multi-model failover & VLM streaming
│   └── vlm_client.py            # OpenRouter multimodal VLM client + 429 cooldown logic
├── ui/
│   └── app.py                   # Editorial Streamlit interface with upload, gallery & dark/light theme
├── evaluation/
│   ├── ragas_eval.py            # LLM-as-judge evaluation harness
│   └── eval_results.json        # Baseline per-question evaluation results
└── tests/
    └── test_smoke.py            # Automated API, multi-format, visual & table smoke tests
```

---

## Quick Start

### Prerequisites
- Groq API key (`GROQ_API_KEY`) and optional `OPENROUTER_API_KEY` (for Visual RAG VLM analysis)
- Embeddings: [Ollama](https://ollama.com/) locally with `mxbai-embed-large` pulled, or `EMBED_PROVIDER=local_onnx` for CPU-only / cloud runs

### Local Python
```bash
git clone https://github.com/adiswork066-ux/RAGitus_Advanced-RAG.git
cd RAGitus_Advanced-RAG
git checkout devops-setup
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
streamlit run ui/app.py
```

### Local Docker Compose
```bash
docker compose up -d --build
```
UI runs at `http://localhost:8501` and API at `http://localhost:8000` (override ports with `API_HOST_PORT` / `UI_HOST_PORT`).

### AWS Stack (Compose + Caddy HTTPS)
```bash
docker compose -f docker-compose.aws.yml --env-file .env up -d
```

### Local Kubernetes (`kind`)
```powershell
kind create cluster --name ragitus
kubectl apply -f k8s/namespace.yaml
kubectl -n ragitus create secret generic ragitus-secret --from-env-file=.env
kubectl apply -f k8s/
.\deploy.ps1 -Tag v6
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness + ChromaDB, Groq, OpenRouter, Visual RAG & Ollama status |
| `POST` | `/upload` | Upload & ingest supported documents with streaming JSON progress |
| `POST` | `/ask` | Ask a question (`text/plain; charset=utf-8` stream + `X-RAGitus-Visuals` header) |
| `GET` | `/documents` | List indexed document collections |
| `GET` | `/visuals/{collection_name}` | List extracted PNG crops for a collection |
| `GET` | `/visual/{collection_name}/{image_filename}` | Serve an extracted chart/figure image safely |
| `DELETE` | `/document/{collection_name}` | Remove collection, SQLite rows, BM25 cache, source file & visuals (`ADMIN_TOKEN` when configured) |
| `POST` | `/reset_memory` | Clear conversation history for a session |

---

## Author

**Aditya Chotalia** — Final Year B.Tech (IoT / CSE)  
[LinkedIn](https://www.linkedin.com/in/aditya-chotalia-6a5bbb284) · [GitHub](https://github.com/adiswork066-ux) · adichotalia@gmail.com
