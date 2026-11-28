# Kivi — System Architecture & Engineering Specification

> **Single Source of Truth** for developers and AI coding assistants (**Neon**, **Hydrogen**, and **Claude Code**).
>
> **Repository:** `https://github.com/ankeshkashyap/kivi.git`

## 1. Executive Summary & Core Philosophy

**Kivi** is a zero-budget, research-grade **Multi-Source AI Knowledge Assistant** that enables users to upload heterogeneous documents, link individual webpages, and analyze structured CSV datasets inside isolated personal workspaces.

Unlike thin LLM chat wrappers, Kivi treats parsed text, visual document elements (diagrams, charts, scanned pages), and structured tabular datasets as first-class entities. Every answer is grounded in verifiable source provenance, real numerical computations, and transparent evidence inspection.

### 1.1 Non-Negotiable Zero-Budget Mandate (₹0)

Kivi operates under a strict **₹0 operating cost** constraint:

1. **No paid API fallbacks** and no automatic billing escalation.

2. **No paid vector databases**, cloud PostgreSQL, managed Redis, paid object storage, or GPU rentals.

3. **Cost over speed:** Slow local CPU inference, batched visual calls, and delayed asynchronous queuing during free-tier quota exhaustion are explicitly acceptable trade-offs.

4. **No local generative LLM dependency:** Local hardware cannot practically run Ollama/local generative LLMs; local CPU inference is reserved strictly for lightweight embedding and cross-encoder reranker models (validated via hardware benchmarking).

5. **Graceful degradation:** If hosted generative or vision quotas are exhausted (`429 RESOURCE_EXHAUSTED`), Kivi must preserve uploaded files, index ordinary text locally, queue visual/LLM tasks with backoff, surface partial-completion status, and remain searchable.

### 1.2 Decision Register (Locked vs. Open)

AI assistants must **never** alter locked decisions without flagging a verified technical impossibility, and must **never** silently finalize open decisions without explicit validation.

| Category | Status | Specification | 
| ----- | ----- | ----- | 
| **Product Name** | Locked | **Kivi** (root workspace `kivi/`) | 
| **Budget** | Locked | Strictly ₹0 | 
| **Frontend Stack** | Locked | React + TypeScript + Vite + Tailwind CSS + ESLint | 
| **Frontend Layout** | Locked | Enterprise SaaS 3-pane research workspace (Document Explorer, AI Chat, Evidence Viewer); no generic blue/indigo templates, heavy gradients, glassmorphism, or emoji clutter | 
| **Backend Stack** | Locked | FastAPI (Python 3.11+, root `.venv`), SQLAlchemy 2.x, Alembic | 
| **Unified Datastore** | Locked | PostgreSQL 16 + `pgvector` + PostgreSQL Full-Text Search (Docker `pgvector/pgvector:pg16`). ChromaDB rejected. | 
| **Background Queue** | Locked | Redis (`redis:7-alpine`) + Celery workers | 
| **File Storage** | Locked | Local filesystem (`storage/`) separated from relational metadata | 
| **Authentication** | Locked | Email/Password (Argon2 + stateless JWT) + Google OAuth 2.0 | 
| **Workspace Model** | Locked | Multiple isolated personal workspaces; backend-enforced ownership; future-proofed for memberships | 
| **MVP Input Formats** | Locked | Digital PDF, Scanned PDF (OCR), DOCX, PPTX, TXT, Markdown, CSV (computed analytics), Individual Webpage URL | 
| **Deferred Formats** | Locked | XLSX, audio, video, YouTube transcripts, full-domain crawling, collaborative permissions, long-term cross-chat memory | 
| **RAG Architecture** | Locked | Conversation-aware query rewriting, controlled multi-query expansion, Hybrid Retrieval (Dense + Lexical), Reciprocal Rank Fusion (RRF), Local Cross-Encoder Reranking | 
| **Generative / Vision** | Locked | Gemini API Free Tier (primary) + free hosted vision options via provider abstraction; intelligent hybrid 5-stage visual pipeline with batching & content-hash caching | 
| **CSV Engine** | Locked | Actual computation via Pandas and/or DuckDB inside a restricted execution layer (zero arbitrary LLM Python or unrestricted SQL) | 
| **Open Choices (TBD)** | **Open** | Exact local embedding model & dimensions, exact cross-encoder model, exact Gemini/vision model versions, PDF/table parser tuning, FTS vs. BM25 extension, chunk size/overlap & $K$ values, color palette, frontend PDF viewer (`react-pdf`), charting library (`Recharts`), state manager (Zustand/Context), upload/CSV size caps, free deployment targets | 

## 2. Overall System Design

### 2.1 High-Level Architecture Diagram

```
+-----------------------------------------------------------------------------------+
|                        FRONTEND (React + TS + Vite + Tailwind)                    |
|  +-----------------------+  +-------------------------+  +---------------------+  |
|  |   Document Explorer   |  |  AI Conversation Panel  |  |   Evidence Viewer   |  |
|  | Workspaces, Uploads,  |  | Markdown, Citations,    |  | PDF Page Jump,      |  |
|  | Live Job Status Poll  |  | Charts, Follow-up Chat  |  | Diagrams & Tables   |  |
|  +-----------+-----------+  +------------+------------+  +----------+----------+  |
+--------------|---------------------------|--------------------------|-------------+
               | REST / JSON (JWT Bearer)  |                          | Asset Fetch
               v                           v                          v
+-----------------------------------------------------------------------------------+
|                         BACKEND ORCHESTRATOR (FastAPI)                            |
|  +--------------+  +----------------+  +------------------+  +-----------------+  |
|  | Auth & RBAC  |  | Ingestion API  |  |  RAG Orchestrator|  | CSV Analytics   |  |
|  | Argon2/JWT   |  | Validation &   |  | Rewrite -> Multi |  | Plan Validator  |  |
|  | Google OAuth |  | SSRF Guard     |  | Hybrid -> RRF -> |  | Restricted      |  |
|  | Isolation    |  | Job Enqueue    |  | Rerank -> Cite   |  | Pandas/DuckDB   |  |
|  +------+-------+  +-------+--------+  +--------+---------+  +--------+--------+  |
+---------|------------------|--------------------|---------------------|-----------+
          |                  |                    |                     |
          |       Enqueue    |                    | Local CPU           | Read-Only
          |        Jobs      v                    | Embeddings/Rerank   v
          |         +-----------------+           |            +-----------------+
          |         |  Redis Broker   |           |            | Local Storage   |
          |         | (redis:7-alpine)|           |            | storage/        |
          |         +--------+--------+           |            |  ├── originals/ |
          |                  |                    |            |  ├── assets/    |
          |                  v                    |            |  └── datasets/  |
          |         +-----------------+           |            +-----------------+
          |         | Celery Workers  |           |
          |         | Parse, OCR,     |-----------+-------> [Free Hosted LLM/Vision]
          |         | Visual Batch,   |    Rate-Limited     (Gemini API Free Tier)
          |         | Chunk & Embed   |    Backoff/Cache
          |         +--------+--------+
          |                  |
          v                  v
+-----------------------------------------------------------------------------------+
|                  UNIFIED DATASTORE (PostgreSQL 16 + pgvector)                     |
|  +-------------------------+  +----------------------+  +----------------------+  |
|  | Relational Metadata     |  | Vector Index (HNSW)  |  | Full-Text Search     |  |
|  | Users, Workspaces, Jobs |  | pgvector Embeddings  |  | tsvector + GIN Index |  |
|  | Elements, Chats, Cache  |  | Cosine Distance (<=>)|  | Lexical Ranking      |  |
|  +-------------------------+  +----------------------+  +----------------------+  |
+-----------------------------------------------------------------------------------+

```

### 2.2 Core Subsystem Workflows

#### A. Asynchronous Multimodal Ingestion Pipeline (5-Stage Hybrid Strategy)

HTTP requests never block on heavy parsing, OCR, or embeddings.

1. **Upload & Validation (FastAPI):** Verifies workspace ownership, MIME/magic bytes, file-size bounds, archive safety (ZIP-bomb guards), or SSRF checks for URLs. Writes original binary to local disk (`storage/workspaces/{workspace_id}/sources/{source_id}/`), computes `SHA-256` content hash, inserts `sources` and `ingestion_jobs` (`QUEUED`), and dispatches to Celery via Redis.

2. **Stage 1 — Programmatic Extraction (Celery):** Extracts native digital text, tables (preserved as structured Markdown/JSON), embedded images, and page/slide provenance metadata (`PyMuPDF`, `python-docx`, `python-pptx`, HTML readability cleaner).

3. **Stage 2 — Conditional Local OCR:** Detects pages with insufficient extractable text and executes local OCR (e.g., Tesseract), retaining page-level provenance and bounding coordinates where available.

4. **Stage 3 — Visual Triage:** Classifies extracted visual elements. Programmatically extracted tables and decorative icons skip Vision LLM calls; only complex diagrams, charts, flowcharts, and unreadable visual tables proceed.

5. **Stage 4 & 5 — Batched Vision Interpretation & Content-Hash Caching:** Before calling a free hosted Vision API, workers check `visual_cache` by `(content_hash, model_name, prompt_version)`. Uncached images are grouped into provider-compliant batches. On `429 RESOURCE_EXHAUSTED`, Celery requeues with exponential backoff while allowing text chunks to finish (`PARTIALLY_COMPLETED`).

6. **Chunking, Local Embedding & Dual Indexing:** Document-aware chunking preserves heading hierarchy, page/slide numbers, and `element_id` links. Local CPU `sentence-transformers` generates dense vectors stored in `pgvector`; PostgreSQL triggers/columns populate `tsvector` for Full-Text Search.

#### B. Advanced Hybrid RAG & Conversational Query Flow

1. **Intent Routing:** FastAPI classifies whether the user query targets unstructured workspace sources, an uploaded CSV dataset, or a hybrid comparison of both.

2. **Conversation-Aware Query Rewriting:** Using recent conversation turns, the orchestrator resolves pronouns and ellipses (e.g., *"What are its limitations?"*) into a self-contained retrieval query without treating prior AI responses as factual truth.

3. **Controlled Multi-Query Expansion:** Generates targeted lexical/semantic variations only when ambiguity or complexity warrants it, strictly conserving free-tier API quotas.

4. **Hybrid Retrieval (Workspace-Scoped):**

   * **Dense Retrieval:** Embeds query locally and queries `pgvector` via cosine distance (`<=>`) filtered strictly by `workspace_id`.

   * **Lexical Retrieval:** Searches PostgreSQL `tsvector` using `websearch_to_tsquery` filtered by `workspace_id`. *(Note: PostgreSQL `ts_rank_cd` is explicitly tracked as FTS ranking, never mislabeled as BM25 unless a genuine BM25 extension is adopted.)*

5. **Reciprocal Rank Fusion (RRF):** Combines ranked lists from dense, lexical, and multi-query sub-retrievals without relying on incompatible raw score scales:
   

   $$
   \text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
   $$

   
   where $k$ is typically $60$ (configurable during evaluation) and $\text{rank}_r(d)$ is the $1$-indexed position of chunk $d$ in retrieval list $r$. Retrieval origin metadata is preserved for benchmarking.

6. **Local Cross-Encoder Reranking:** Scores the top $N$ fused candidates (e.g., top 15–25) jointly with the standalone query using a local CPU cross-encoder, selecting the top $M$ chunks (e.g., 5–7) for context construction.

7. **Grounded Synthesis & Citation Verification:** Sends strictly delimited `<evidence>` blocks (tagged with `chunk_id`, `source_title`, `page_or_slide`, `element_id`) to Gemini Free Tier with a prompt-injection-resistant system instruction. Post-processing verifies every emitted citation maps to an actual retrieved database ID; otherwise, citations are stripped/flagged and insufficient evidence triggers explicit abstention.

#### C. Restricted CSV Analytical Engine

1. **Schema Profiling:** On CSV upload, backend validates encoding/size, inspects column names, inferred types, null counts, row/column dimensions, and sample values (never dumping entire raw CSVs into LLM context).

2. **Structured Plan Generation:** On analytical queries, the LLM receives the dataset schema and outputs a strict JSON analytical plan (or validated read-only DuckDB SQL subset) specifying operation type (`aggregate`, `groupby`, `filter`, `trend`, `missing_values`, `anomaly`, `compare`) and optional chart specification.

3. **Validation & Sandboxed Execution:** The execution layer enforces:

   * Read-only access limited solely to the authenticated workspace's CSV file.

   * Strict AST/schema whitelist (zero `eval`, `exec`, arbitrary Python, or DDL/DML SQL).

   * Hard execution timeout, memory cap, and result row limit.

4. **Grounded Explanation & Charting:** Computed numbers and structured chart data are returned directly to the frontend and passed to the LLM purely for natural-language interpretation. The response explicitly separates **document-extracted facts**, **CSV-computed values**, and **model interpretation**.

#### D. Security & Guardrails Architecture

* **Workspace Authorization:** Every query (`SELECT`, vector search, FTS, CSV read, file download) injects `WHERE workspace_id = :workspace_id` after verifying `workspace.owner_id == current_user.id`. Never rely on frontend filtering.

* **SSRF Protection (Webpage Ingestion):** Restrict schemes to `http`/`https`, resolve DNS prior to connection, reject loopback (`127.0.0.0/8`, `::1`), RFC1918 private ranges, link-local/cloud metadata IPs (`169.254.169.254`), validate every redirect hop, enforce strict timeouts and max byte limits.

* **Prompt Injection Defense:** Treat all retrieved text, OCR output, and webpage HTML as untrusted data wrapped in strict boundary tags; system policy explicitly prohibits executing instructions embedded within source documents.

* **Secrets Hygiene:** `.env` is excluded from Git and protected by local write-guard hooks; `.env.example` documents required keys without secrets.

## 3. Database Schema (PostgreSQL 16 + `pgvector`)

All primary keys use `UUID` (`gen_random_uuid()`) to prevent ID enumeration across workspaces. Every multi-tenant table carries `workspace_id` with cascading deletes and composite indexes to guarantee fast, isolated retrieval.

### 3.1 Entity-Relationship Overview

```
users (1) ──────────< (N) oauth_accounts
  │
  └─(1)──────────────< (N) workspaces
                             │
                             ├──< (N) sources ──< (N) ingestion_jobs
                             │          │
                             │          ├──< (N) document_elements ──> visual_cache (by content_hash)
                             │          ├──< (N) chunks (embedding vector + tsvector)
                             │          └──< (0..1) csv_datasets
                             │
                             └──< (N) conversations ──< (N) messages ──< (N) citations

```

### 3.2 Extensions & Custom Enums

```
CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "vector";

-- Source formats supported in MVP
CREATE TYPE source_type_enum AS ENUM (
    'pdf', 'docx', 'pptx', 'txt', 'markdown', 'csv', 'webpage'
);

-- Granular asynchronous ingestion states
CREATE TYPE ingestion_status_enum AS ENUM (
    'uploaded', 'queued', 'extracting', 'ocr_processing',
    'visual_analysis', 'chunking', 'embedding', 'indexing',
    'completed', 'partially_completed', 'failed'
);

-- Multimodal element classification
CREATE TYPE element_type_enum AS ENUM (
    'text', 'table', 'image', 'diagram', 'chart', 'slide', 'ocr_page'
);

-- Chat roles & evidence grounding labels
CREATE TYPE message_role_enum AS ENUM ('user', 'assistant', 'system');
CREATE TYPE evidence_level_enum AS ENUM ('strong', 'partial', 'insufficient', 'computed');

```

### 3.3 Core Tables

#### 1. `users` & `oauth_accounts`

Future-proofed for both Email/Password (Argon2) and Google OAuth 2.0.

| Column | Type | Constraints | Notes | 
| ----- | ----- | ----- | ----- | 
| `id` | `UUID` | `PK, DEFAULT gen_random_uuid()` | User identifier | 
| `email` | `VARCHAR(255)` | `UNIQUE, NOT NULL` | Normalized lowercase | 
| `password_hash` | `TEXT` | `NULLABLE` | Argon2 hash; `NULL` for OAuth-only users | 
| `full_name` | `VARCHAR(150)` | `NULLABLE` | Display name | 
| `is_active` | `BOOLEAN` | `NOT NULL, DEFAULT TRUE` | Account status | 
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 

**`oauth_accounts`**: `id (UUID PK)`, `user_id (UUID FK -> users.id ON DELETE CASCADE)`, `provider (VARCHAR(50) NOT NULL, e.g., 'google')`, `provider_account_id (VARCHAR(255) NOT NULL)`, `created_at (TIMESTAMPTZ)`. Unique constraint on `(provider, provider_account_id)`.

#### 2. `workspaces`

Isolated knowledge containers. *(Future collaboration can attach a `workspace_members(workspace_id, user_id, role)` join table without breaking `owner_id`.)*

| Column | Type | Constraints | Notes | 
| ----- | ----- | ----- | ----- | 
| `id` | `UUID` | `PK, DEFAULT gen_random_uuid()` | Workspace identifier | 
| `owner_id` | `UUID` | `FK -> users.id ON DELETE CASCADE, NOT NULL` | Strict ownership check | 
| `name` | `VARCHAR(150)` | `NOT NULL` | e.g., "ML Research" | 
| `description` | `TEXT` | `NULLABLE` | Optional workspace summary | 
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 

*Indexes:* `idx_workspaces_owner_id (owner_id)`.

#### 3. `sources`

Represents every uploaded file, CSV dataset, or ingested webpage inside a workspace.

| Column | Type | Constraints | Notes | 
| ----- | ----- | ----- | ----- | 
| `id` | `UUID` | `PK, DEFAULT gen_random_uuid()` | Source identifier | 
| `workspace_id` | `UUID` | `FK -> workspaces.id ON DELETE CASCADE, NOT NULL` | Isolation boundary | 
| `title` | `VARCHAR(255)` | `NOT NULL` | Original filename or webpage title | 
| `source_type` | `source_type_enum` | `NOT NULL` | `pdf`, `csv`, `webpage`, etc. | 
| `storage_path` | `TEXT` | `NULLABLE` | Relative local disk path | 
| `original_url` | `TEXT` | `NULLABLE` | Populated for `webpage` sources | 
| `mime_type` | `VARCHAR(127)` | `NULLABLE` | Validated MIME type | 
| `file_size_bytes` | `BIGINT` | `NULLABLE` | Size on disk | 
| `content_hash` | `CHAR(64)` | `NOT NULL` | `SHA-256` for deduplication & cache invalidation | 
| `status` | `ingestion_status_enum` | `NOT NULL, DEFAULT 'uploaded'` | Denormalized latest job status | 
| `page_count` | `INTEGER` | `NULLABLE` | Total pages or slides | 
| `metadata_json` | `JSONB` | `NOT NULL, DEFAULT '{}'` | Author, fetch timestamp, parser flags | 
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 

*Indexes:* `idx_sources_workspace_id (workspace_id)`, `idx_sources_workspace_hash (workspace_id, content_hash)`.

#### 4. `ingestion_jobs`

Tracks Celery task lifecycles, retry counts, stage milestones, and quota-deferral state.

| Column | Type | Constraints | Notes | 
| ----- | ----- | ----- | ----- | 
| `id` | `UUID` | `PK, DEFAULT gen_random_uuid()` | Job ID | 
| `workspace_id` | `UUID` | `FK -> workspaces.id ON DELETE CASCADE, NOT NULL` |  | 
| `source_id` | `UUID` | `FK -> sources.id ON DELETE CASCADE, NOT NULL` |  | 
| `celery_task_id` | `VARCHAR(255)` | `NULLABLE` | Active Celery task reference | 
| `status` | `ingestion_status_enum` | `NOT NULL, DEFAULT 'queued'` | Current state | 
| `completed_stages` | `JSONB` | `NOT NULL, DEFAULT '[]'` | e.g., `["extracting", "chunking"]` (no fake % progress) | 
| `retry_count` | `INTEGER` | `NOT NULL, DEFAULT 0` | Quota/error retries | 
| `next_retry_at` | `TIMESTAMPTZ` | `NULLABLE` | Set on `429` backoff | 
| `error_message` | `TEXT` | `NULLABLE` | Sanitized user-safe diagnostic | 
| `started_at` | `TIMESTAMPTZ` | `NULLABLE` |  | 
| `completed_at` | `TIMESTAMPTZ` | `NULLABLE` |  | 
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 

*Indexes:* `idx_jobs_workspace_source (workspace_id, source_id)`, `idx_jobs_status (status)`.

#### 5. `document_elements` & `visual_cache`

Preserves original extracted visual assets, structured tables, and OCR blocks with exact provenance.

| Column (`document_elements`) | Type | Constraints | Notes | 
| ----- | ----- | ----- | ----- | 
| `id` | `UUID` | `PK, DEFAULT gen_random_uuid()` | Stable element ID for citations | 
| `workspace_id` | `UUID` | `FK -> workspaces.id ON DELETE CASCADE, NOT NULL` |  | 
| `source_id` | `UUID` | `FK -> sources.id ON DELETE CASCADE, NOT NULL` |  | 
| `element_type` | `element_type_enum` | `NOT NULL` | `table`, `image`, `diagram`, `chart`, etc. | 
| `page_or_slide_num` | `INTEGER` | `NULLABLE` | 1-indexed page/slide number | 
| `bbox_json` | `JSONB` | `NULLABLE` | Coordinates `{x0, y0, x1, y1, page_w, page_h}` | 
| `asset_path` | `TEXT` | `NULLABLE` | Local path to cropped PNG/JPG asset | 
| `raw_content` | `TEXT` | `NULLABLE` | Structured Markdown/JSON table or OCR text | 
| `vision_description` | `TEXT` | `NULLABLE` | Cached/generated semantic description | 
| `content_hash` | `CHAR(64)` | `NULLABLE` | `SHA-256` of image bytes for cache lookup | 
| `vision_status` | `VARCHAR(32)` | `NOT NULL, DEFAULT 'not_needed'` | `not_needed`, `pending`, `completed`, `deferred_quota`, `failed` | 
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 

**`visual_cache`**: Prevents redundant free-tier Vision API calls across unchanged assets.

* `id (UUID PK)`, `content_hash (CHAR(64) NOT NULL)`, `model_name (VARCHAR(100) NOT NULL)`, `prompt_version (VARCHAR(32) NOT NULL)`, `description (TEXT NOT NULL)`, `created_at (TIMESTAMPTZ)`.

* Unique index on `(content_hash, model_name, prompt_version)`.

#### 6. `chunks` (Unified Dense + Lexical Search Table)

Stores searchable text and visual-description chunks with both `pgvector` embeddings and PostgreSQL Full-Text Search vectors.

| Column | Type | Constraints | Notes | 
| ----- | ----- | ----- | ----- | 
| `id` | `UUID` | `PK, DEFAULT gen_random_uuid()` | Chunk identifier | 
| `workspace_id` | `UUID` | `FK -> workspaces.id ON DELETE CASCADE, NOT NULL` | Mandatory retrieval filter | 
| `source_id` | `UUID` | `FK -> sources.id ON DELETE CASCADE, NOT NULL` |  | 
| `element_id` | `UUID` | `FK -> document_elements.id ON DELETE SET NULL, NULLABLE` | Links visual/table chunks back to asset | 
| `chunk_index` | `INTEGER` | `NOT NULL` | Sequential order within source | 
| `content` | `TEXT` | `NOT NULL` | Clean chunk text or visual description | 
| `page_or_slide_num` | `INTEGER` | `NULLABLE` | Citation provenance | 
| `section_heading` | `VARCHAR(255)` | `NULLABLE` | Nearest parent heading | 
| `token_count` | `INTEGER` | `NOT NULL` | Context budgeting | 
| `embedding_model` | `VARCHAR(100)` | `NULLABLE` | Tracks model version for re-indexing | 
| `embedding` | `VECTOR(384)` | `NULLABLE` | Dimension finalized in Day 5 benchmark (e.g., 384 for MiniLM) | 
| `search_vector` | `TSVECTOR` | \`GENERATED ALWAYS AS (to_tsvector('english', coalesce(section_heading,'') |  | 
| `metadata_json` | `JSONB` | `NOT NULL, DEFAULT '{}'` | Char offsets, bbox refs, chunking strategy | 
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 

*Critical Retrieval Indexes:*

```
CREATE INDEX idx_chunks_workspace_source ON chunks (workspace_id, source_id);
CREATE INDEX idx_chunks_search_vector_gin ON chunks USING GIN (search_vector);
CREATE INDEX idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

```

#### 7. `csv_datasets`

Stores lightweight metadata and profiled schemas for CSV files while keeping raw rows on local disk for DuckDB/Pandas execution.

| Column | Type | Constraints | Notes | 
| ----- | ----- | ----- | ----- | 
| `id` | `UUID` | `PK, DEFAULT gen_random_uuid()` | Dataset identifier | 
| `workspace_id` | `UUID` | `FK -> workspaces.id ON DELETE CASCADE, NOT NULL` |  | 
| `source_id` | `UUID` | `FK -> sources.id ON DELETE CASCADE, UNIQUE, NOT NULL` | 1:1 with CSV source | 
| `row_count` | `INTEGER` | `NOT NULL` |  | 
| `column_count` | `INTEGER` | `NOT NULL` |  | 
| `schema_json` | `JSONB` | `NOT NULL` | `[{name, dtype, null_count, sample_values, min, max}]` | 
| `summary_stats_json` | `JSONB` | `NOT NULL, DEFAULT '{}'` | Compact numeric/categorical summary | 
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` |  | 

#### 8. `conversations`, `messages` & `citations`

Persists research chat threads, structured analytical payloads, and verified citation provenance.

* **`conversations`**: `id (UUID PK)`, `workspace_id (UUID FK -> workspaces.id ON DELETE CASCADE)`, `user_id (UUID FK -> users.id ON DELETE CASCADE)`, `title (VARCHAR(255) NOT NULL)`, `created_at`, `updated_at`.

* **`messages`**:

  * `id (UUID PK)`, `conversation_id (UUID FK -> conversations.id ON DELETE CASCADE)`, `role (message_role_enum NOT NULL)`, `content (TEXT NOT NULL)`

  * `standalone_query (TEXT NULLABLE)` — rewritten retrieval query for debugging/transparency

  * `evidence_level (evidence_level_enum NULLABLE)` — `strong`, `partial`, `insufficient`, `computed`

  * `analytics_payload (JSONB NULLABLE)` — computed tables, executed query spec, and chart JSON for CSV queries

  * `retrieval_trace_json (JSONB NULLABLE)` — RRF/rerank telemetry (latency, top chunk scores, origin)

  * `created_at (TIMESTAMPTZ NOT NULL DEFAULT NOW())`

* **`citations`**:

  * `id (UUID PK)`, `message_id (UUID FK -> messages.id ON DELETE CASCADE)`, `citation_index (INTEGER NOT NULL)` (e.g., `[1]`, `[2]`)

  * `source_id (UUID FK -> sources.id ON DELETE CASCADE)`

  * `chunk_id (UUID FK -> chunks.id ON DELETE SET NULL, NULLABLE)`

  * `element_id (UUID FK -> document_elements.id ON DELETE SET NULL, NULLABLE)`

  * `page_or_slide_num (INTEGER NULLABLE)`

  * `excerpt (TEXT NOT NULL)` — verbatim supporting snippet

  * `source_url (TEXT NULLABLE)` — populated for webpage provenance

## 4. Repository Folder Structure

Reflects the active Day 1 Windows/VS Code scaffold (`D:\kivi`) and the target modular layout for Days 2–15.

```
kivi/
├── .venv/                          # Root Python 3.11+ virtual environment (gitignored)
├── .vscode/                        # Local VS Code interpreter/Pylance settings (gitignored)
├── .gitignore                      # Ignores .venv/, .env, .vscode/, storage/, node_modules/
├── architecture.md                 # THIS FILE — Single Source of Truth
├── docker-compose.yml              # pgvector/pgvector:pg16 + redis:7-alpine (kivi_pgdata volume)
│
├── storage/                        # Local zero-budget file storage (gitignored)
│   └── workspaces/
│       └── {workspace_id}/
│           └── {source_id}/
│               ├── original.*      # Raw uploaded PDF/DOCX/PPTX/CSV/HTML
│               └── assets/         # Extracted PNG diagrams, charts, page renders
│
├── backend/
│   ├── .env                        # Local secrets & DATABASE_URL (gitignored, hook-protected)
│   ├── .env.example                # Safe tracked environment variable template
│   ├── alembic.ini                 # Alembic config (URL dynamically overridden in env.py)
│   ├── requirements.txt            # Pinned Python dependencies
│   ├── main.py                     # FastAPI entry point, CORS, router registration, /health
│   ├── database.py                 # SQLAlchemy engine, SessionLocal, Declarative Base, get_db
│   │
│   ├── alembic/                    # Database migrations
│   │   ├── env.py                  # Loads .env & Base.metadata
│   │   ├── script.py.mako
│   │   └── versions/
│   │       └── 9b150de94ccc_initial_setup.py
│   │
│   ├── core/                       # Cross-cutting infrastructure & security
│   │   ├── config.py               # Pydantic settings (env loading, quota limits, upload caps)
│   │   ├── security.py             # Argon2 password hashing, JWT sign/verify, OAuth helpers
│   │   ├── dependencies.py         # get_current_user, verify_workspace_owner
│   │   ├── ssrf.py                 # Webpage URL & IP validation guard
│   │   └── rate_limiter.py         # Centralized free-tier API quota & backoff tracker
│   │
│   ├── models/                     # SQLAlchemy 2.0 ORM models
│   │   ├── __init__.py             # Exports all models for Alembic autogenerate
│   │   ├── user.py                 # User, OAuthAccount
│   │   ├── workspace.py            # Workspace
│   │   ├── source.py               # Source, IngestionJob, DocumentElement, VisualCache
│   │   ├── chunk.py                # Chunk (pgvector + tsvector)
│   │   ├── dataset.py              # CsvDataset
│   │   └── conversation.py         # Conversation, Message, Citation
│   │
│   ├── schemas/                    # Pydantic v2 request/response DTOs
│   │   ├── auth.py
│   │   ├── workspace.py
│   │   ├── source.py
│   │   ├── chat.py
│   │   └── analytics.py
│   │
│   ├── routers/                    # FastAPI route handlers (/api/v1/...)
│   │   ├── auth.py                 # Register, login, refresh, Google OAuth
│   │   ├── workspaces.py           # Workspace CRUD
│   │   ├── sources.py              # File upload, URL ingest, source list/delete, asset serving
│   │   ├── jobs.py                 # Ingestion job status & retry triggers
│   │   ├── chat.py                 # Conversations, RAG Q&A, citation lookup
│   │   └── analytics.py            # CSV schema inspection & direct analytical queries
│   │
│   ├── services/                   # Pure business logic & AI pipelines (independently testable)
│   │   ├── storage.py              # Safe local filesystem read/write/hash/delete
│   │   ├── ingestion/
│   │   │   ├── validator.py        # MIME/magic-byte/size/zip-bomb checks
│   │   │   ├── parsers.py          # PDF, DOCX, PPTX, TXT, MD, Webpage extractors
│   │   │   ├── ocr.py              # Local Tesseract OCR for scanned pages
│   │   │   ├── vision.py           # Triage, batching, caching, vision provider adapter
│   │   │   └── chunker.py          # Structure-aware chunking with provenance metadata
│   │   ├── rag/
│   │   │   ├── embeddings.py       # Local CPU sentence-transformers singleton wrapper
│   │   │   ├── retrieval.py        # Dense (pgvector), Lexical (FTS), RRF fusion
│   │   │   ├── reranker.py         # Local CPU cross-encoder reranker
│   │   │   ├── query_rewriter.py   # Follow-up resolution & controlled multi-query
│   │   │   └── synthesizer.py      # Context builder, Gemini adapter, citation verifier
│   │   ├── analytics/
│   │   │   ├── profiler.py         # CSV schema & summary profiler
│   │   │   ├── planner.py          # NL -> structured analytical plan / safe SQL
│   │   │   └── executor.py         # Restricted read-only Pandas/DuckDB runner
│   │   └── providers/
│   │       ├── base.py             # Abstract LLM & Vision provider interfaces
│   │       └── gemini.py           # Gemini Free Tier client with retry/backoff
│   │
│   ├── workers/                    # Celery asynchronous task layer
│   │   ├── celery_app.py           # Redis broker & queue config
│   │   └── tasks.py                # Idempotent ingestion, OCR, vision batch, embed tasks
│   │
│   ├── evaluation/                 # Offline AI evaluation suite (Day 15)
│   │   ├── dataset.json            # Manually verified QA & relevant chunk ground truth
│   │   ├── benchmark_retrieval.py  # Recall@K, MRR, nDCG@K across 5 retrieval modes
│   │   └── benchmark_hardware.py   # CPU/RAM profiling for local embedding & reranker models
│   │
│   └── tests/                      # Pytest unit & integration tests (isolation, SSRF, CSV)
│
└── frontend/                       # React + TypeScript + Vite + Tailwind CSS + ESLint
    ├── index.html
    ├── package.json
    ├── vite.config.ts
    ├── tsconfig.json
    ├── eslint.config.js
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── index.css               # Tailwind entry & design tokens
        ├── api/                    # Typed HTTP client & endpoint wrappers
        │   ├── client.ts           # Fetch/Axios instance with JWT interceptor
        │   ├── auth.ts
        │   ├── workspaces.ts
        │   ├── sources.ts
        │   └── chat.ts
        ├── types/                  # Shared TypeScript interfaces mirroring Pydantic schemas
        │   └── api.ts
        ├── store/                  # Workspace, active conversation & evidence viewer state
        │   └── workspaceStore.ts
        ├── pages/                  # Route-level views
        │   ├── LoginPage.tsx
        │   ├── RegisterPage.tsx
        │   └── WorkspacePage.tsx   # Main 3-pane research workspace
        └── components/
            ├── layout/             # Compact TopNav, 3-pane responsive shell
            ├── explorer/           # Left pane: Workspace switcher, upload dropzone, job badges
            ├── chat/               # Center pane: Message list, inline citations, CSV charts
            ├── evidence/           # Right pane: PDF page viewer, diagram/table inspector
            └── common/             # Bordered cards, buttons, status pills, modals

```

## 5. REST API Contracts

* **Base URL:** `/api/v1` (Health check remains at `/health`)

* **Authentication:** `Authorization: Bearer <access_token>` on all protected routes.

* **Authorization Rule:** Every `/workspaces/{workspace_id}/...` endpoint verifies that `workspace_id` exists **and** belongs to `current_user`. Unauthorized lookups return `404 Not Found` (preventing workspace ID enumeration).

* **Standard Error Envelope:**

```
{
  "error": {
    "code": "WORKSPACE_NOT_FOUND",
    "message": "The requested workspace does not exist or access is denied.",
    "details": null
  }
}

```

### 5.1 System Health

| Method | Endpoint | Auth | Description | 
| ----- | ----- | ----- | ----- | 
| `GET` | `/health` | Public | Verifies FastAPI liveness, PostgreSQL connectivity, and Redis status. | 

### 5.2 Authentication (`/api/v1/auth`)

| Method | Endpoint | Auth | Description | 
| ----- | ----- | ----- | ----- | 
| `POST` | `/auth/register` | Public | Register with `{ email, password, full_name }`. Hashes with Argon2. Returns `201` + user & tokens. | 
| `POST` | `/auth/login` | Public | Authenticate with `{ email, password }`. Returns `{ access_token, token_type: "bearer", user }`. | 
| `GET` | `/auth/me` | JWT | Returns current authenticated user profile. | 
| `GET` | `/auth/google/login` | Public | Initiates Google OAuth 2.0 redirect with signed `state` nonce. | 
| `GET` | `/auth/google/callback` | Public | Validates `state` & code, links/creates user + `oauth_accounts`, issues JWT. | 

### 5.3 Workspaces (`/api/v1/workspaces`)

| Method | Endpoint | Auth | Request / Response Contract | 
| ----- | ----- | ----- | ----- | 
| `GET` | `/workspaces` | JWT | Lists all workspaces owned by `current_user` with source counts. | 
| `POST` | `/workspaces` | JWT | Body: `{ name, description? }`. Returns `201 Created` workspace object. | 
| `GET` | `/workspaces/{workspace_id}` | JWT | Returns workspace details + aggregate source/dataset stats. | 
| `PATCH` | `/workspaces/{workspace_id}` | JWT | Body: `{ name?, description? }`. Updates owned workspace. | 
| `DELETE` | `/workspaces/{workspace_id}` | JWT | Deletes workspace, cascades DB records, cleans up local `storage/` files. Returns `204`. | 

### 5.4 Sources & Ingestion (`/api/v1/workspaces/{workspace_id}/sources`)

| Method | Endpoint | Auth | Request / Response Contract | 
| ----- | ----- | ----- | ----- | 
| `POST` | `/workspaces/{workspace_id}/sources/upload` | JWT | `multipart/form-data` (`file`). Validates MIME/size, saves locally, enqueues Celery job. Returns `202 Accepted` with `{ source, job }`. | 
| `POST` | `/workspaces/{workspace_id}/sources/webpage` | JWT | Body: `{ url }`. Runs SSRF guard, creates webpage source, enqueues Celery job. Returns `202 Accepted` with `{ source, job }`. | 
| `GET` | `/workspaces/{workspace_id}/sources` | JWT | Lists workspace sources with `source_type`, `status`, `page_count`, and latest `job` stage. | 
| `GET` | `/workspaces/{workspace_id}/sources/{source_id}` | JWT | Full source metadata, extracted `document_elements` summary, and `csv_dataset` schema (if CSV). | 
| `DELETE` | `/workspaces/{workspace_id}/sources/{source_id}` | JWT | Deletes source, chunks, embeddings, elements, and local disk files. Returns `204`. | 
| `GET` | `/workspaces/{workspace_id}/sources/{source_id}/file` | JWT | Streams original PDF/file for Evidence Viewer (`react-pdf`) with strict workspace auth check. | 
| `GET` | `/workspaces/{workspace_id}/elements/{element_id}/asset` | JWT | Streams extracted diagram/chart PNG or returns structured table JSON for Evidence Viewer. | 

### 5.5 Ingestion Job Monitoring (`/api/v1/workspaces/{workspace_id}/jobs`)

| Method | Endpoint | Auth | Request / Response Contract | 
| ----- | ----- | ----- | ----- | 
| `GET` | `/workspaces/{workspace_id}/jobs` | JWT | Returns active/recent jobs for frontend polling (`status`, `completed_stages`, `retry_count`, `next_retry_at`, `error_message`). | 
| `GET` | `/workspaces/{workspace_id}/jobs/{job_id}` | JWT | Granular status for a single ingestion job. | 
| `POST` | `/workspaces/{workspace_id}/jobs/{job_id}/retry` | JWT | Re-enqueues a `failed` or `partially_completed` job idempotently. | 

### 5.6 Conversations, RAG Q&A & Citations (`/api/v1/workspaces/{workspace_id}/conversations`)

| Method | Endpoint | Auth | Request / Response Contract | 
| ----- | ----- | ----- | ----- | 
| `GET` | `/workspaces/{workspace_id}/conversations` | JWT | Lists conversations inside the workspace ordered by `updated_at DESC`. | 
| `POST` | `/workspaces/{workspace_id}/conversations` | JWT | Body: `{ title? }`. Creates a new research conversation. | 
| `GET` | `/workspaces/{workspace_id}/conversations/{conv_id}/messages` | JWT | Returns ordered messages with nested `citations` and `analytics_payload`. | 
| `DELETE` | `/workspaces/{workspace_id}/conversations/{conv_id}` | JWT | Deletes conversation and associated messages/citations. | 
| `POST` | `/workspaces/{workspace_id}/conversations/{conv_id}/ask` | JWT | Executes Hybrid RAG and/or CSV analytical pipeline. See payload contract below. | 

**`POST .../ask` Request Payload:**

```
{
  "query": "Compare the accuracy in Paper A against the top model in my experiments CSV.",
  "source_ids": ["optional-uuid-filter-list"],
  "enable_multi_query": true
}

```

**`POST .../ask` Response Payload (`200 OK`):**

```
{
  "message_id": "uuid",
  "role": "assistant",
  "content": "Paper A reports a top-1 accuracy of 89.4% [1]. Computed directly from your experiments.csv dataset, Model_X achieved the highest accuracy at 91.2%...",
  "standalone_query": "Compare accuracy reported in Paper A with maximum accuracy in experiments.csv",
  "evidence_level": "strong",
  "citations": [
    {
      "id": "uuid",
      "citation_index": 1,
      "source_id": "uuid",
      "source_title": "Paper_A.pdf",
      "source_type": "pdf",
      "chunk_id": "uuid",
      "element_id": "uuid-or-null",
      "page_or_slide_num": 14,
      "excerpt": "Our proposed encoder achieves 89.4% top-1 accuracy on the validation split.",
      "bbox": { "x0": 72, "y0": 410, "x1": 520, "y1": 455 }
    }
  ],
  "analytics_payload": {
    "dataset_id": "uuid",
    "operation_summary": "SELECT model_name, MAX(accuracy) AS max_accuracy FROM dataset GROUP BY model_name ORDER BY max_accuracy DESC LIMIT 5",
    "computed_table": [
      { "model_name": "Model_X", "max_accuracy": 91.2 },
      { "model_name": "Model_Y", "max_accuracy": 88.7 }
    ],
    "chart_spec": {
      "chart_type": "bar",
      "title": "Top Models by Accuracy (%)",
      "x_key": "model_name",
      "y_key": "max_accuracy",
      "data": [
        { "model_name": "Model_X", "max_accuracy": 91.2 },
        { "model_name": "Model_Y", "max_accuracy": 88.7 }
      ]
    }
  },
  "retrieval_trace": {
    "retrieval_ms": 142,
    "rerank_ms": 210,
    "llm_ms": 1340,
    "candidates_fused": 20,
    "chunks_used": 6,
    "quota_degraded": false
  }
}

```

### 5.7 Direct CSV Analytics Inspection (`/api/v1/workspaces/{workspace_id}/datasets`)

| Method | Endpoint | Auth | Request / Response Contract | 
| ----- | ----- | ----- | ----- | 
| `GET` | `/workspaces/{workspace_id}/datasets` | JWT | Lists all profiled CSV datasets in the workspace. | 
| `GET` | `/workspaces/{workspace_id}/datasets/{dataset_id}/schema` | JWT | Returns `row_count`, `column_count`, column types, missing counts, and summary stats. | 
| `POST` | `/workspaces/{workspace_id}/datasets/{dataset_id}/query` | JWT | Direct natural-language analytical query scoped to a specific CSV dataset; returns `analytics_payload` + explanation. | 

## 6. 15-Day Implementation Roadmap (Reference for Neon & Hydrogen)

This section serves as the operational sprint plan for **Neon**, **Hydrogen**, and **Claude Code**.

### 6.1 Mandatory Agent Execution Rules

Before executing any day's micro-task, coding agents must follow these rules:

1. **Investigate First:** Read `architecture.md` and inspect relevant existing files before modifying code.

2. **Micro-Tasks Only:** Implement one cohesive vertical slice at a time (never dump massive multi-subsystem boilerplate in a single edit).

3. **Explicit UI Skill Routing:** For any frontend UI/styling task (Days 12–14), explicitly consult local UI/design-system skill files before writing components.

4. **Zero-Budget & Preservation Check:** Never introduce paid services/SDKs. Verify existing endpoints, migrations, and tests remain intact after every change.

5. **Explain Architectural Decisions:** Conclude each task with a brief summary of why specific design/implementation choices were made.

6. **Git Hygiene:** Use atomic Conventional Commits following the **50/72 rule** and imperative mood (e.g., `feat(auth): implement argon2 jwt login`). Never commit `.env`, `.venv/`, or `.vscode/`.

### 6.2 Phase 0 Pre-Flight Hardware & Quota Checks (Validate Before Day 5 & Day 8)

* **Local CPU Benchmark:** Measure RAM & latency for candidate embedding (`all-MiniLM-L6-v2` or equivalent) and cross-encoder (`bge-reranker-base` / `ms-marco-MiniLM-L-6-v2`) models alongside Docker Postgres + Redis.

* **PDF/OCR Check:** Confirm `PyMuPDF` (`fitz`) + local `Tesseract` binary availability on Windows.

* **Gemini Free Tier Limits:** Verify current RPM/RPD/TPM quotas in Google AI Studio to calibrate `core/rate_limiter.py` and Celery retry backoff.

### 6.3 Day-by-Day Execution Schedule

| Day | Milestone | Core Engineering Tasks | Study Topics (Developer Mastery) | Status | 
| ----- | ----- | ----- | ----- | ----- | 
| **Day 1** | **Project Scaffolding & Database Setup** | Initialize FastAPI (`backend/`), React + TS + Vite + ESLint (`frontend/`), Docker Compose (`pgvector:pg16` + `redis:7-alpine`), root `.venv`, SQLAlchemy Base, Alembic dynamic `.env` wiring, Git repo sync. | PostgreSQL `pgvector` basics, Docker Compose persistent volumes, SQLAlchemy & Alembic migrations. | **COMPLETE** | 
| **Day 2** | **Authentication & Workspace Isolation** | Create `User`, `OAuthAccount`, `Workspace` models + Alembic migration. Implement Argon2 + stateless JWT auth (`/register`, `/login`, `/me`), `get_current_user` dependency, Workspace CRUD with strict backend ownership checks, and Google OAuth 2.0 callback foundation. | Argon2 hashing, JWT stateless auth, FastAPI `Depends()` security patterns, OAuth 2.0 `state`/callback flow. | **NEXT** | 
| **Day 3** | **Ingestion Pipeline Foundation** | Create `Source` & `IngestionJob` models. Build local file storage service, MIME/magic-byte/size validation, file upload & webpage URL (SSRF-guarded) endpoints. Configure Redis + Celery workers and idempotent job state machine. | Celery worker architecture, Redis broker queues, idempotent task design, SSRF defenses. | Pending | 
| **Day 4** | **Basic Text Parsing & Chunking** | Implement Digital PDF (`PyMuPDF`), DOCX, PPTX, TXT, Markdown, and single-webpage readability extractors. Build structure-aware chunking preserving `page_or_slide_num`, `section_heading`, and source metadata. | Recursive vs. structural/semantic chunking, overlap tuning, provenance preservation. | Pending | 
| **Day 5** | **Local Embeddings & Vector Storage** | Benchmark and integrate lightweight local CPU `sentence-transformers` model. Add `Chunk` model with `VECTOR(dim)` column and HNSW index. Implement Celery embedding task and standalone dense vector query check. | Dense embeddings, cosine distance (`<=>`), HNSW index trade-offs, local CPU model loading. | Pending | 
| **Day 6** | **Hybrid Search (Dense + FTS + RRF)** | Add PostgreSQL `TSVECTOR` generated column + GIN index on `chunks`. Implement workspace-scoped lexical search and dense vector search. Fuse ranked lists using Reciprocal Rank Fusion ($\text{RRF}$) while preserving candidate provenance. | Lexical retrieval (FTS vs. BM25), GIN indexes, Reciprocal Rank Fusion math. | Pending | 
| **Day 7** | **Advanced Retrieval & Cross-Encoder Reranking** | Implement controlled multi-query expansion (quota-aware) and integrate a local CPU cross-encoder reranker to re-score the top 15–25 RRF candidates down to the top 5–7 evidence chunks. | Bi-encoders vs. cross-encoders, multi-query recall gains vs. API quota cost. | Pending | 
| **Day 8** | **Generative AI & Conversation Memory** | Build provider abstraction (`services/providers/gemini.py`) for Gemini Free Tier. Create `Conversation` and `Message` tables. Implement follow-up query rewriting and prompt-injection-resistant grounded context injection. | Prompt engineering for grounded RAG, conversation memory windowing, prompt-injection isolation. | Pending | 
| **Day 9** | **Citations & Evidence Mapping** | Create `Citation` table. Enforce structured citation output mapped strictly to retrieved `chunk_id` / `element_id` / `page_or_slide_num`. Implement citation verification and explicit insufficient-evidence abstention (`evidence_level`). | Structured LLM outputs, citation verification pipelines, hallucination/abstention handling. | Pending | 
| **Day 10** | **Multimodal Extraction, OCR & Vision Caching** | Add `DocumentElement` and `VisualCache` tables. Integrate Tesseract OCR for scanned PDFs. Extract PDF/PPTX tables & images, implement visual triage, batch complex diagrams for Vision API, and cache by `SHA-256` content hash. | Multimodal LLM prompting, image content hashing, OCR bounding boxes, quota-safe batching. | Pending | 
| **Day 11** | **CSV Analytical Engine** | Create `CsvDataset` table & schema profiler. Build restricted Pandas/DuckDB execution layer (read-only, workspace-scoped, AST/SQL validated, time/memory bounded). Generate real computed results and structured chart payloads. | Text-to-SQL / Text-to-Pandas safety, sandboxed execution, separating computation from narration. | Pending | 
| **Day 12** | **Frontend Document Explorer & State** | Configure Tailwind design tokens (professional enterprise SaaS aesthetic). Build auth screens, workspace switcher, left Document Explorer sidebar, drag-and-drop upload, URL modal, and smart polling for Celery job statuses. | React state architecture (Zustand/Context), TypeScript API clients, non-spammy job polling. | Pending | 
| **Day 13** | **Frontend AI Chat & Data Charts** | Build center AI Conversation Panel: markdown/LaTeX rendering, interactive inline citation badges, evidence-level indicators, follow-up thread list, and interactive CSV chart rendering (e.g., Recharts). | Safe Markdown/LaTeX rendering in React, mapping structured JSON payloads to charts. | Pending | 
| **Day 14** | **Frontend Evidence Viewer** | Build right Evidence Viewer panel: integrate browser PDF viewer (e.g., `react-pdf`) that jumps directly to cited page numbers, displays highlighted excerpts, renders extracted diagrams/tables, and adapts responsively. | Browser PDF rendering, cross-pane synchronized React state, secure authenticated asset streaming. | Pending | 
| **Day 15** | **Evaluation, Rate Limiting & Hardening** | Finalize centralized rate-limiter & exponential backoff for `429` handling. Build manually verified evaluation dataset (`evaluation/dataset.json`) and benchmark Recall@K, MRR, and nDCG@K across all 5 retrieval modes. Run workspace isolation, SSRF, and CSV security tests. | Information Retrieval metrics ($\text{Recall}@K$, $\text{MRR}$, $\text{nDCG}@K$), circuit breakers & backoff, AI QA. | Pending | 

## 7. Evaluation & Verification Criteria (MVP Sign-Off)

Kivi's MVP is complete only when verified across both engineering reliability and measurable AI quality:

1. **Retrieval Benchmarks (`backend/evaluation/benchmark_retrieval.py`):**
   Compare (1) Vector-only, (2) Keyword-only, (3) Hybrid RRF, (4) Hybrid + Cross-Encoder Reranking, and (5) Hybrid + Multi-Query using:

   * $\text{Recall}@K$

   * $\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$

   * $\text{nDCG}@K$

   * End-to-end latency breakdown (retrieval, rerank, generation) and API call count.

2. **Citation & Faithfulness Checks:** Every emitted citation resolves to a real `chunk_id` or `element_id` in the active workspace; unanswerable queries return `evidence_level: "insufficient"` without fabricating numbers or page references.

3. **Multimodal & OCR Verification:** Image-only diagrams and scanned PDF pages are retrievable, cached against duplicate Vision calls, and inspectable as original assets in the Evidence Viewer.

4. **CSV Numerical Accuracy & Sandboxing:** Computed metrics match independent ground-truth calculations; attempts to inject arbitrary Python, system commands, or cross-workspace file paths are rejected.

5. **Zero-Budget Resilience:** Local embeddings and reranking operate offline without crashing; simulated Gemini `429` responses pause and requeue Celery tasks cleanly without paid fallbacks.