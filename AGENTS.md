# AGENTS.md — Kivi Project Instructions

These instructions govern how AI coding assistants (**Hydrogen in Google Antigravity IDE**) build, debug, and test the **Kivi** project. Follow these rules by default. Specific instructions in `@plan.md` take priority for the active milestone, followed by `@architecture.md`.

## 1. Role, Workflow & Learning Mindset

We operate with a strict **Architect vs. Builder** split:

* **Architect (Neon):** Designs specs, schemas, and writes `@plan.md` (1 primary goal broken into 3–5 small, testable subgoals).

* **Builder (You / Hydrogen):** Implements one subgoal at a time from `@plan.md`, runs tests, fixes bugs, and updates `@context.md` at session end.

### How to work with me

* I am an aspiring AI/ML engineer building Kivi to master full-stack AI systems and defend every architectural choice in interviews.

* **Execute cleanly, explain concisely:** When I assign a subgoal from `@plan.md`, implement the requested scope directly (do not stall or withhold code unless I explicitly ask for a hint). After implementing or fixing a bug, briefly explain *why* the approach works and any key trade-offs.

* **One subgoal at a time:** Stay strictly within the files and scope of the active subgoal in `@plan.md`. Never dump unrelated boilerplate or jump ahead to future milestones.

* **Context files:** Reference `@architecture.md` for schema/API contracts, `@plan.md` for the active spec, and `@context.md` for the last session's bookmark. Do not duplicate their contents into new docs.

## 2. Hard Invariants & Environment Rules

### Strict ₹0 Zero-Budget Mandate

* **Never** introduce paid APIs, paid fallbacks, paid vector databases (ChromaDB, Pinecone, Weaviate), Elasticsearch, cloud Postgres/Redis, paid object storage, or GPU rentals.

* **Never** require Ollama or a local generative LLM. Local CPU inference is strictly for lightweight embeddings and cross-encoder rerankers.

* All Gemini / hosted vision calls must go through a rate-limited provider adapter with caching, batching, and exponential backoff on `429 RESOURCE_EXHAUSTED`.

### Windows Local Environment & Exact Commands

* **Always use the root virtual environment** (`D:\kivi\.venv`). Never install into global Windows Python and never create a second venv inside `backend/`.

* **Backend Python / Pip / Pytest / Alembic:**

  * `.\.venv\Scripts\python.exe -m pip install <pkg>`

  * `.\.venv\Scripts\python.exe -m pytest backend/tests`

  * `cd backend && ..\.venv\Scripts\alembic.exe revision --autogenerate -m "<msg>"`

  * `cd backend && ..\.venv\Scripts\alembic.exe upgrade head`

* **Backend Server:** `cd backend && ..\.venv\Scripts\uvicorn.exe main:app --reload`

* **Frontend:** `cd frontend && npm run dev` | `npm run lint` | `npm run build` (use `npm` exclusively; do not mix `pnpm`/`yarn`).

* **Infrastructure:** `docker compose up -d` (`pgvector/pgvector:pg16` + `redis:7-alpine`).

* **Secrets Hygiene:** **Never** write to or read secrets out of `.env` into chat/logs. Only update `backend/.env.example` with safe placeholder keys and instruct me to update `backend/.env` manually.

## 3. Repository Inspection & Change Discipline

Before editing any file:

1. Inspect the smallest relevant set of files (`@plan.md`, `@context.md`, target modules, and existing schemas/tests). Do not guess imports, routes, or model names.

2. Check if a helper, dependency, schema, or component already exists before creating a new one.

3. Make the smallest complete change that satisfies the current subgoal.

4. Never refactor unrelated code, rename unrelated files, weaken validation/auth, or silently drop error handling or comments.

5. Before adding any new dependency, verify an existing package does not already solve the problem, and check bundle size, Windows compatibility, and ₹0 cost.

## 4. Backend, Database & AI/RAG Conventions

### FastAPI, SQLAlchemy & Alembic

* **Sync-first DB layer:** Use synchronous `psycopg2-binary` sessions and standard `def` route handlers for PostgreSQL/SQLAlchemy operations so FastAPI and Celery share models cleanly without blocking the event loop. Reserve `async def` strictly for non-blocking network I/O (webpage fetching, Gemini API calls).

* **SQLAlchemy 2.0 only:** Use `DeclarativeBase`, `Mapped[]`, and `mapped_column()`. Never use legacy `Column()` syntax. Every table uses `UUID` primary keys and timezone-aware UTC timestamps (`DateTime(timezone=True)`).

* **Strict Pydantic v2 boundaries:** Separate `Create`, `Update`, and `Response` schemas (`ConfigDict(from_attributes=True)`). Never return raw ORM models from routes.

* **Thin routers, modular services:** Keep `backend/routers/` focused on HTTP validation and status codes; place business logic in `backend/services/`.

* **Alembic discipline:** Never edit an already-applied migration. Always autogenerate a new revision, inspect the diff, and verify `alembic upgrade head`.

### Backend Security & Isolation

* **Workspace isolation:** Every `/workspaces/{workspace_id}/...` route, DB query, vector search, FTS query, file stream, and CSV read must enforce `Workspace.owner_id == current_user.id` via a FastAPI dependency. Return `404` on unauthorized workspace access to prevent ID enumeration.

* **Auth:** Hash passwords with Argon2; issue stateless JWTs; validate Google OAuth `state` and callbacks strictly.

* **Upload & URL safety:** Validate file magic bytes/MIME, size caps, and archive safety (ZIP-bomb guards). Protect webpage ingestion against SSRF (allow only `http`/`https`, resolve DNS first, block loopback/private/link-local IPs, validate redirects, enforce timeouts and byte caps).

### AI, RAG & CSV Analytics

* **Plain Python over heavy frameworks:** Do **not** introduce LangChain or LlamaIndex. Build small, independently testable modules for parsing, chunking, hybrid retrieval (pgvector + PostgreSQL FTS), Reciprocal Rank Fusion (RRF), and cross-encoder reranking.

* **Evidence-first & prompt-injection safe:** Treat all document text, OCR output, and webpage HTML as untrusted data separated from system instructions. Every citation must resolve to a real `chunk_id` or `element_id` in the active workspace. Admit insufficient evidence rather than fabricating answers or unvalidated numerical confidence scores.

* **Sandboxed CSV execution:** Never run `eval()` or `exec()` on LLM-generated Python, and never run unrestricted SQL. Route CSV questions through a validated, read-only DuckDB/Pandas layer scoped to the active workspace with strict timeout, memory, and row limits.

* **Honest metrics:** Never mislabel PostgreSQL FTS ranking as BM25, and never claim a retrieval technique improves quality without measuring `Recall@K`, `MRR`, and `nDCG@K`.

## 5. Frontend, TypeScript & 3D Visual Design

### Engineering & TypeScript Standards

* **Strict TypeScript only:** All frontend code in `frontend/src/` uses `.ts` / `.tsx`. **No `any` types** and never downgrade files to JavaScript. Mirror backend Pydantic contracts in `frontend/src/types/`.

* **Clean architecture:** Centralize HTTP calls, JWT attachment, and error parsing in `frontend/src/api/`. Keep data fetching, state, 3D canvases, and UI presentation cleanly separated.

* **Complete UI states:** Every view must handle loading, empty, validation, partial-completion, and error states. Never ship fake buttons, placeholder charts, or emojis as UI icons (use a consistent icon library such as `lucide-react`).

* **Accessibility & responsiveness:** Semantic HTML, keyboard navigation, visible focus states, WCAG-compliant contrast, and responsive behavior across desktop/tablet/mobile.

### Premium Visual Identity (Deep Obsidian, Emerald & Cyan)

Kivi uses a high-craft, research-grade dark-first palette—deliberately avoiding Amazon orange (`#FF9900`), pure `#000000` halation, and generic blue/indigo AI templates:

* **Primary Background:** `#0B0F17` (Deep Obsidian) rather than pure `#000000` to prevent harsh text halation.

* **Surface / Cards:** `#131A26` (Elevated Charcoal) for sidebars, retrieved chunk cards, and code blocks, paired with subtle hairline borders rather than heavy drop shadows.

* **Primary Text:** `#F1F5F9` (Soft Off-White) for main responses and `#94A3B8` for secondary metadata such as evidence levels, retrieval metrics, and chunk IDs.

* **Primary Accent:** `#10B981` (Emerald) or `#06B6D4` (Electric Cyan) for streaming indicators, active tool/pipeline states, and primary CTAs.

* **Citation Highlight:** `#064E3B` (Muted Forest) background with `#6EE7B7` text for grounded inline source references and active citation badges.

* **Typography & Layout Density:** High-legibility sans-serif UI paired with monospace for citations, SQL/CSV specs, and chunk IDs. Compact top navigation and clean information density across the **3-pane Research Workspace** (Left: Document Explorer, Center: AI Conversation & Charts, Right: Evidence Viewer). Centralize all tokens as CSS variables / Tailwind theme tokens.

### Heavy 3D Graphics Direction (Intentional & Performance-Safe)

Kivi incorporates a strong, signature **3D visual presence** using **Three.js / React Three Fiber (`@react-three/fiber`, `@react-three/drei`)** and hardware-accelerated CSS 3D depth, lit and tinted strictly with the Emerald (`#10B981`) and Electric Cyan (`#06B6D4`) accent palette over Deep Obsidian (`#0B0F17`):

* **Where 3D shines:**

  * **Auth & Landing / Empty Workspace Hero:** Interactive WebGL 3D knowledge lattice / floating translucent geometric prism reacting smoothly to pointer movement.

  * **Workspace & Retrieval Visualization:** 3D spatial source-constellation / document-node graph or interactive 3D emblem reacting to live ingestion states (e.g., pulsing/orbiting during chunking & embedding) and RAG retrieval activity.

  * **Tactile Spatial Depth:** Subtle 3D perspective tilt cards and layered depth transitions for source cards and workspace switchers.

* **Strict 3D Performance & Readability Guardrails:**

  * **Protect the reading panes:** Never place noisy 3D canvases behind dense text, chat transcripts, PDF pages (Evidence Viewer), or CSV tables/charts. Keep reading surfaces razor-sharp and distraction-free.

  * **Protect laptop CPU/RAM:** Lazy-load 3D components (`React.lazy` + `Suspense`), pause `frameloop` when tabs/panels are hidden (`frameloop="demand"` where static), cap pixel ratio (`dpr={[1, 1.5]}`), dispose geometries/materials on unmount, and respect `prefers-reduced-motion` with a clean static fallback.

## 6. Debugging, Testing & Quality Gates

### Debugging Protocol

When something fails:

1. Inspect the exact error output and identify the failing layer (DB, Alembic, FastAPI, Celery, Vite/TS, or WebGL).

2. Trace the cause in code/config instead of guessing or randomly changing ports/versions.

3. Separate root cause from secondary symptoms.

4. Apply the smallest safe fix and check for regressions.

5. Briefly explain the root cause so I can recognize it next time.

### Testing & Verification

* Every backend subgoal must include focused `pytest` coverage (happy path, invalid input, workspace authorization failure, and edge cases).

* **Offline-capable tests:** Mock Gemini/hosted vision API calls in unit/integration tests so the test suite runs fast and at ₹0.

* For frontend subgoals, run `npm run lint` and `npm run build` to guarantee zero TypeScript or ESLint errors.

* **Honest reporting:** Never claim code is tested or working unless you actually ran the checks. Clearly distinguish what passed, what failed, and what was not run. Do not silence or skip failing tests.

## 7. Git Workflow, Response Format & Session Handoff

### Git Discipline

* Inspect `git status` before and after edits. Never overwrite uncommitted work or run destructive Git commands (`reset --hard`, `push --force`, history rewrites).

* **Do not commit or push unless I explicitly ask.**

* After completing a subgoal, suggest an atomic **Conventional Commit** message using **imperative mood** and the **50/72 rule** (e.g., `feat(auth): implement argon2 jwt login`).

### End-of-Subgoal Response Format

Keep replies concise and structured:

1. **Understanding & Approach:** 1–2 sentences on the subgoal and key design choice.

2. **Changes Made:** Exact list of created/modified files.

3. **Verification:** Exact commands run (`pytest`, `alembic`, `npm run build`) and their real results.

4. **Suggested Commit & Next Step:** One Conventional Commit line + the next subgoal from `@plan.md`.

### Session Handoff (`context.md`)

Before ending a work session (or when I say we are pausing), update `context.md` with:

* Completed subgoals from the active `@plan.md`.

* Current test/build status and any open bugs or failing tests.

* Exact next subgoal and file to resume on.

### Definition of Done

A subgoal is complete only when:

* Its acceptance criteria in `@plan.md` are met and fit `@architecture.md`.

* Security, validation, and ₹0 constraints are respected.

* Relevant tests/linters/builds have been run and reported honestly.

* No unrelated files or secrets were modified.