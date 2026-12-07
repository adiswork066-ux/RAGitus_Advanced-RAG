# DEVOPS_STATUS.md (live checklist and evidence log)

Agent: update this file after every phase. Only record what you actually observed.

**Date started:** 2026-12-07  |  **Resume due:** end of day 2026-12-07
**Branch:** devops-setup  |  **Project:** RAGitus

## Environment (verified on 2026-12-07)
- OS: Windows, PowerShell
- Total RAM: 15.71 GB
- Disk space (`C:`): `7.77 GB` free (after user freed storage)
- Docker Desktop / Engine: `29.10.1 / 29.10.1` (running)
- kubectl client: `v1.34.1` (Kustomize `v5.7.1`)
- Python (host): `3.14.5`
- kind: `v0.33.0` (`winget install Kubernetes.kind`)
- trivy: `0.77.0` (`winget install AquaSecurity.Trivy`)
- Embeddings: Ollama (`mxbai-embed-large`) via `OLLAMA_URL` (`http://localhost:11434/api/embeddings` default; `http://host.docker.internal:11434/api/embeddings` in containers)

## Checklist
- [x] Phase 0: preflight and discovery report
- [x] Phase 1: Dockerfile + .dockerignore
- [x] Phase 2: Docker Compose
- [x] Phase 3: GitLab CI/CD (`.gitlab-ci.yml` + `tests/test_smoke.py`; not pushed to GitLab remote)
- [x] Phase 4: Trivy hardening (image + config scanned, hardened, gates exit 0)
- [x] Phase 5: Kubernetes (`kind` cluster `ragitus` deployed, pods Ready, port-forward verified, `trivy config k8s/` 0 findings)
- [ ] Phase 6 (optional): ZAP / Snyk / SonarQube / Jenkins
- [x] Phase 7: resume bullets

## Discovery report (Phase 0)
- **Entry points & ports:**
  - FastAPI API: `uvicorn api.main:app --port 8000` (routes: `/health`, `/upload`, `/ask`, `/documents`, `/document/{collection_name}`, `/reset_memory`)
  - Streamlit UI: `streamlit run ui/app.py` (port `8501`, reads `API_URL`, defaults to `http://localhost:8000`)
- **Environment variable NAMES (`.env` not read):**
  - Runtime: `GROQ_API_KEY`, `OLLAMA_URL`, `API_URL`, `FLASHRANK_CACHE_DIR`, `BM25_CACHE_DIR`
  - Evaluation (`evaluation/ragas_eval.py`): `OPENROUTER_API_KEY`, `EVAL_JUDGE_PROVIDER`, `NVIDIA_API_KEY`, `CEREBRAS_API_KEY`, `GEMINI_API_KEY`
- **Data & log directories (`config.py`, `ingestion/table_extractor.py`, `retrieval/retriever.py`):**
  - `data/pdfs/`, `vectorstore/chroma_db/`, `vectorstore/tables.db`, `vectorstore/bm25` (via `BM25_CACHE_DIR`), `logs/`
- **Model downloads & Ollama usage:**
  - Embeddings: `mxbai-embed-large` via Ollama (`OLLAMA_URL`)
  - Reranker: FlashRank `Ranker()` (`ms-marco-TinyBERT-L-2-v2`) lazy-loaded via `get_reranker()` using `FLASHRANK_CACHE_DIR`
  - LLM: Groq API (`openai/gpt-oss-120b`)

## Evidence log
| Phase | What was run | Result / key numbers |
|---|---|---|
| Phase 0 | `git checkout -B devops-setup`, CIM RAM check, `docker version`, `kubectl version --client`, `python --version`, `winget install` for `kind` & `trivy` | Branch `devops-setup`; RAM 15.71 GB; Docker 29.3.1 (updated to 29.10.1); kubectl v1.34.1; Python 3.14.5; `kind` v0.33.0 & `trivy` 0.77.0 installed |
| Phase 1 | `python -m unittest discover -s tests -v`; `docker build -t ragitus:v1 .`; `docker run --rm ragitus:v1 id`; `docker run --rm -e GROQ_API_KEY=test ragitus:v1 python -c "import api.main; print('api import ok')"` | 3/3 smoke tests passed; multi-stage `ragitus:v1` built on `python:3.14.5-slim` (`421MB` initial / `446MB` hardened content size; `1.77GB` / `1.87GB` unpacked); `uid=10001(appuser)`; `api import ok` |
| Phase 2 | `$env:API_HOST_PORT='8001'; docker compose up -d` (port 8000 held by `vaultora-paperless-webserver-1`), probed `/health`, `/documents`, `/_stcore/health`, `UI->API`, `docker compose restart api`, `docker compose down` | `ragitus-api` healthy, `ragitus-ui` healthy; `/health` 200 OK; `/documents` 200 OK; `/_stcore/health` `ok`; `UI->API: http://api:8000` OK; `PERSISTENCE_OK` across restart |
| Phase 3 | Authored `.gitlab-ci.yml` (`test` -> `build` -> `trivy_scan` with Kaniko + Trivy `--severity HIGH,CRITICAL --exit-code 1`) and `tests/test_smoke.py` | Local smoke suite passed (3/3); pipeline not yet pushed to a GitLab remote |
| Phase 4 | `trivy config --severity MEDIUM,HIGH,CRITICAL .`; `trivy image --scanners vuln --severity HIGH,CRITICAL` before & after hardening (`apt-get upgrade`, `streamlit==1.68.0`, `pillow==13.0.0`, `python-multipart>=0.0.30`, `setuptools>=78.1.1`, `.trivyignore`) | `trivy config .`: **2 HIGH (`KSV-0014`) -> 0 misconfigurations** across all 8 files. `trivy image`: **185 -> 82** total HIGH/CRITICAL (Debian `137 -> 77` with `0` fixable; Python `48 -> 5`, fixing 42 Pillow + 1 python-multipart + 1 setuptools CVE); `TRIVY_IMG_EXIT=0` & `TRIVY_CFG_EXIT=0` with `--ignore-unfixed` and `.trivyignore` (4 unfixable `chromadb 1.5.9` CVEs + 1 base SBOM `setuptools 70.3.0` false positive) |
| Phase 5 | `kind delete cluster --name ragitus`; `kind create cluster --name ragitus` (`kindest/node:v1.37.0`); `kind load docker-image ragitus:v1 --name ragitus`; `kubectl create secret generic ragitus-secret --from-env-file=.env`; `kubectl apply -f k8s/`; `kubectl rollout status`; `kubectl port-forward`; `trivy config --severity MEDIUM,HIGH,CRITICAL k8s/` | Recreated cluster cleanly (cleared corrupted snapshot from earlier low-disk failure). `ragitus-api` (`1/1 Running`, 0 restarts) & `ragitus-ui` (`1/1 Running`, 0 restarts), PVC `ragitus-storage` (`5Gi RWO`) `Bound`, 2 `ClusterIP` Services, `ConfigMap`, `Secret`, `Namespace` deployed. `port-forward` verified: `/health` 200 (`groq_api_key_set: true`), `/documents` 200, `/_stcore/health` `ok`, UI HTTP `200`. `trivy config k8s/` reported **0 misconfigurations** across all 7 manifests |

## Metrics for the resume (verified values only)
- Image (`ragitus:v1` multi-stage `python:3.14.5-slim`, non-root `uid=10001`): `446 MB` content size (`1.87 GB` unpacked disk usage; hardened with `apt-get upgrade` + `tesseract-ocr`)
- Trivy config misconfigurations (`trivy config .` MEDIUM/HIGH/CRITICAL): **2 HIGH -> 0** across 8 files (`Dockerfile` + 7 `k8s/*.yaml`)
- Trivy image HIGH/CRITICAL findings (before / after hardening): **185 -> 82** (resolved all **60** fixable Debian OS CVEs and **44** fixable Python CVEs across `pillow`, `python-multipart`, and `setuptools`; **0** fixable HIGH/CRITICAL remaining, exit code `0` with documented `.trivyignore` for 4 unfixable upstream `chromadb` CVEs)
- Pipeline stages: `test` -> `build` -> `trivy_scan` (`.gitlab-ci.yml` authored; local smoke tests 3/3 passed; not pushed to GitLab remote)
- Kubernetes objects deployed on `kind` (`v0.33.0` / `v1.37.0`): `1` `Namespace` (`ragitus`), `1` `ConfigMap`, `1` `Secret`, `1` `PVC` (`5Gi RWO`), `2` `Deployments` (`ragitus-api`, `ragitus-ui` — both `1/1 Running` with `readOnlyRootFilesystem: true`, `runAsNonRoot`, resource limits & probes), `2` `ClusterIP` `Services` (8 resources total; reachable via `kubectl port-forward`)
- Tier 2 tools actually run: none

## Decisions
- Use `devops-setup` branch exclusively; keep `main` untouched.
- Separate lean runtime dependencies (`requirements.docker.txt`) from `docling` / `ragas` / `sentence-transformers`.
- Parameterize `API_HOST_PORT` / `UI_HOST_PORT` in `docker-compose.yml` (`8000`/`8501` defaults) so Compose can run alongside existing container `vaultora-paperless-webserver-1` on port 8000.
- Lazy-load FlashRank `Ranker` via `FLASHRANK_CACHE_DIR` and parameterize `BM25_CACHE_DIR` so containers run with `readOnlyRootFilesystem: true` and non-root `uid=10001`.
- Recreated `kind` cluster after freeing storage so containerd unpacked `ragitus:v1` cleanly without stale snapshot corruption.

## Resume Bullets (Strictly Verified Evidence Only)
- Containerized RAGitus (FastAPI + Streamlit) using a multi-stage `python:3.14.5-slim` Docker build (`446 MB` content size), non-root execution (`uid=10001`), and health checks; orchestrated services and persistent volumes (`ChromaDB`, `SQLite`, `BM25`) with Docker Compose.
- Authored a GitLab CI/CD pipeline (`test` -> `build` via Kaniko -> `trivy_scan`) gating on `HIGH`/`CRITICAL` vulnerabilities and config misconfigurations, backed by automated smoke tests.
- Hardened container and Kubernetes configurations with Trivy (`0.77.0`), reducing `HIGH`/`CRITICAL` image vulnerabilities from `185` to `82` (resolving all `60` fixable Debian OS CVEs and `44` fixable Python CVEs across `pillow`, `python-multipart`, and `setuptools`) and eliminating `2` `HIGH` (`KSV-0014`) Kubernetes misconfigurations (`readOnlyRootFilesystem: true`).
- Deployed and verified RAGitus on local Kubernetes (`kind` `v0.33.0`) using hardened `Deployments` (`readOnlyRootFilesystem: true`, `runAsNonRoot`, liveness/readiness probes, resource limits), `ClusterIP` `Services`, `ConfigMap`, `Secret`, and a `5Gi` `PVC`, validated via `kubectl port-forward` and `trivy config k8s/`.

**Skills line — DevOps & Security:**
`Docker, Docker Compose, Kubernetes (kind), GitLab CI/CD, Trivy`
*(Only list Tier 1 tools actually used/authored; do not list OWASP ZAP, Snyk, SonarQube, or Jenkins unless run.)*
