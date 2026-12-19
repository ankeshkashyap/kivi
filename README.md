# Kivi — Evidence-Grounded Research Workspace

Kivi is a workspace-isolated, zero-budget (`₹0`) AI research and tabular analytics platform. Upload PDFs, DOCX, PPTX, Markdown, text files, or CSV datasets into isolated workspaces, query them via **Hybrid RAG** (`pgvector` + PostgreSQL FTS + Reciprocal Rank Fusion + local CPU cross-encoder reranking) with clickable `[N]` evidence citations, or run deterministic **DuckDB** analytics rendered with interactive Recharts visualizations—side-by-side with a windowed vertical **PDF & Visual Evidence Viewer**.

---

## Core Capabilities

- **Workspace-Isolated Multi-Tenant Security:** Argon2 password hashing, stateless JWTs, Google OAuth 2.0, and strict `404` ownership isolation across workspaces, documents, chunks, visual assets, CSV datasets, and conversations.
- **Hybrid RAG + Verified Citations:** Combines dense `BAAI/bge-small-en-v1.5` (384-dim `pgvector`) similarity and PostgreSQL `tsvector` lexical search via Reciprocal Rank Fusion (`k=60`), re-scored locally on CPU with `cross-encoder/ms-marco-MiniLM-L6-v2`. Every inline `[N]` citation resolves server-side to a real `chunk_id` and opens directly to the cited page/passage.
- **Multimodal & Document Processing:** Asynchronous Celery ingestion pipeline supporting PDF (PyMuPDF + Tesseract OCR fallback + content-hash deduplicated visual extraction), DOCX, PPTX, TXT, and MD.
- **Sandboxed CSV Analytics:** Translates natural-language questions into schema-validated JSON `AnalyticalPlan`s executed inside an in-memory, read-only DuckDB sandbox (`256 MB` memory cap, external access disabled) with interactive Recharts bar/line/pie/table output.
- **Resilient Free-Tier Gemini Client:** Shared `post_gemini_with_retry` adapter with exponential backoff + jitter, `Retry-After` support, bounded wait budgets, automatic model fallback (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.6-flash` → `gemini-3.8-flash`), and Celery `429`/`503` requeueing.
- **Dark Obsidian 3-Pane Research UI:** Viewport-locked 3-pane workspace (`Sources`, `Chat`, `Evidence`) with collapsible sidebars, custom Dark Obsidian scrollbars, Three.js landing lattice, and windowed vertical PDF rendering.

---

## Tech Stack (100% ₹0 Local-First)

| Layer | Technology |
|---|---|
| **Backend API** | FastAPI, SQLAlchemy 2.0 (sync `psycopg2-binary`), Pydantic v2, Alembic |
| **Database & Queue** | PostgreSQL 16 + `pgvector`, Redis 7, Celery (`--pool=solo` on Windows) |
| **Local AI / ML (CPU)** | `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2`), PyMuPDF, Tesseract OCR |
| **Hosted LLM (Free Tier)** | Google Gemini REST API (`gemini-3.5-flash-lite` + fallback chain) |
| **Tabular Analytics** | DuckDB (in-memory read-only sandbox) + Pandas |
| **Frontend** | React 19, TypeScript, Vite 8, Tailwind CSS v4, `react-pdf`, Recharts, Three.js, GSAP, `lucide-react` |

---

## Local Setup (Windows / Local Dev)

### 1. Start Infrastructure (PostgreSQL + pgvector & Redis)
```powershell
docker compose up -d
```
- PostgreSQL (`pgvector/pgvector:pg16`) is exposed on **`localhost:5433`** (`kivi_user` / `kivi_password` / `kivi_db`).
- Redis (`redis:7-alpine`) is exposed on **`localhost:6379`**.

### 2. Configure Backend Environment
Copy `backend/.env.example` to `backend/.env` and fill in your local values (note port `5433` for host-side `uvicorn`/`alembic`):

| Variable | Default / Example | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql://kivi_user:kivi_password@localhost:5433/kivi_db` | PostgreSQL + pgvector connection string |
| `JWT_SECRET_KEY` | *(long random secret)* | Signing key for JWT access tokens |
| `REDIS_URL` | `redis://localhost:6379/0` | Celery broker & backend |
| `GEMINI_API_KEY` | *(your Gemini API key)* | Free-tier Gemini REST API key |
| `GEMINI_GENERATION_MODEL` | `gemini-3.5-flash-lite` | Primary model for RAG, CSV planning & rewrite |
| `GEMINI_VISION_MODEL` | `gemini-3.5-flash-lite` | Primary model for multimodal image descriptions |
| `GEMINI_EXPANSION_MODEL` | `gemini-3.5-flash-lite` | Primary model for multi-query expansion |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.1-flash-lite,gemini-3.6-flash,gemini-3.8-flash` | Automatic failover chain on `429`/`503`/timeout |
| `GEMINI_TIMEOUT_SECONDS` | `45.0` | HTTP request timeout per Gemini call |
| `GEMINI_MAX_RETRIES` | `2` | Retries per model before failing over |
| `ENABLE_VISION_INTERPRETATION` | `false` | Toggle batched Gemini Vision image descriptions |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | *(optional)* | Enables Google OAuth 2.0 sign-in |
| `FRONTEND_URL` | `http://localhost:5173` | OAuth redirect & CORS target |

### 3. Install Backend Dependencies & Run Migrations
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd backend
..\.venv\Scripts\alembic.exe upgrade head
```

### 4. Start Backend API & Celery Worker
In terminal 1 (FastAPI):
```powershell
cd backend
..\.venv\Scripts\uvicorn.exe main:app --reload
```
In terminal 2 (Celery worker — `--pool=solo` is required on Windows):
```powershell
cd backend
..\.venv\Scripts\celery.exe -A celery_app worker --loglevel=info --pool=solo
```

### 5. Start Frontend Dev Server
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## Testing, Linting & Retrieval Benchmark

### Backend Test Suite (100% Offline, In-Memory SQLite)
```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

### Frontend Type-Check, Build & Lint
```powershell
cd frontend
npm run build
npm run lint
```

## Evaluation & Benchmarks

Both suites evaluate the same public, reproducible corpus (`backend/eval/benchmark_dataset.json`: 18 chunks, 12 queries, `top_k=5`) at `₹0` cost.

### 1. Deterministic Retrieval & Citation Benchmark (`eval/run_benchmark.py` — CI/CD, 0 API calls, `₹0`)
Runs **Lexical-Only**, **Dense-Only** (`BAAI/bge-small-en-v1.5`), **Hybrid RRF** (`k=60`), and **Hybrid RRF + Rerank** (`ms-marco-MiniLM-L6-v2`) locally:
```powershell
cd backend
..\.venv\Scripts\python.exe -m eval.run_benchmark --rerank
```

| Mode | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| Lexical-Only | 0.9583 | 0.8611 | 0.8765 |
| Dense-Only | 1.0000 | 0.9444 | 0.9450 |
| Hybrid RRF | 1.0000 | 0.8750 | 0.9129 |
| Hybrid RRF + Rerank | 1.0000 | 1.0000 | 1.0000 |

Citation faithfulness checks:
- `fully_grounded`: `grounding_rate=1.00` (`2/2`, `orphans=[]`, `ungrounded=[]`)
- `orphan_and_ungrounded_detection`: `grounding_rate=0.33` (`1/3`, `orphans=[9]`, `ungrounded=[2]`)

### 2. End-to-End RAGAS Evaluation (`eval/run_ragas.py` — 12 public queries, `₹0`)
Collects real Hybrid RRF + cross-encoder retrievals and structured Gemini citation answers into `backend/eval/ragas_samples.json`, then scores 4 RAGAS metrics sequentially into `backend/eval/ragas_report.json` (`--reuse-samples` and per-metric `--resume` supported):
```powershell
cd backend
..\.venv\Scripts\python.exe -m eval.run_ragas
```

- **Judge LLM:** `gemini-3.5-flash-lite` (`temperature=0`, automatic fallback to `gemini-3.1-flash-lite` / `gemini-3.6-flash` / `gemini-3.8-flash` on `429`/`503`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (local CPU, 0 external embedding API calls)
- **References:** `Context Recall` uses ground-truth answers derived strictly from `benchmark_dataset.json` (`backend/eval/ragas_references.json`); the other 3 metrics are reference-free
- **Sample count:** 12 public queries (`0` NaN rows; RAGAS `0.4.4`, `RAGAS_DO_NOT_TRACK=true`)

| Metric | Score | Valid Rows |
|---|---:|---:|
| Faithfulness | 0.9667 | 12/12 |
| Answer Relevancy | 0.7784 | 12/12 |
| Context Precision | 0.7083 | 12/12 |
| Context Recall | 1.0000 | 12/12 |
