# Bravo Capital Document Copilot — Build Plan

Bravo Capital analysts use this internal research copilot to ask multi-part questions about SEC filings, verify each claim in one click, and resume private conversations. Read the [client brief](../../client-breif.md) and this plan before proposing or writing code.

**Current step — 6, add Supabase auth, private thread persistence, and safe caching (temporarily deferred while testing the Step 7 UI).** Steps 1–5 are verified (3-way `parse_filters` router, hybrid RRF retrieval, `GET /coverage`, `qwen/qwen4-35b-a3b` grounded generation, `verify_citations` with error-hint fallback, and `"Sorry, my database doesn't have information..."` empty-evidence handling). `frontend/` SPA is scaffolded (Step 7 UI without Supabase auth); Supabase JWT auth, DB thread persistence, and `#page=N` PDF links remain in Steps 6–7.

## Rules for every step

- Follow the ten steps in order. After each change, run `uv run ruff check .` and `uv run pytest` from the project root. Once the frontend is scaffolded, run its lint and build scripts too. Review the actual output and check off work only after verification. Record any failure or blocked check.
- Use typed, async Python 3.12+ with `uv`. Reuse the existing FastAPI and LangGraph modules, keep functions focused, and preserve existing behavior and test coverage except where a requirement explicitly changes it.
- Ground every factual claim in the curated filing corpus. Never invent numbers, dates, or quotes. Identify missing companies, periods, filings, and unsupported conclusions explicitly. Answer supported parts with evidence. Exclude stock picks, investment advice, web searches, and news from analyst answers.
- Enforce authenticated access to private data and preserve claim-level citations through generation, persistence, cache hits, API responses, and history reloads.

## Starting point & target stack

- **FastAPI + LangGraph core:** Extend the FastAPI service in `app/main.py` and the LangGraph `StateGraph` agent in `app/agent.py`. The current boilerplate handles rate limiting (`slowapi`), input/output guardrails (`app/security.py`), in-memory caching (`app/cache.py`), structured logging/metrics (`app/monitoring.py`), and LangSmith tracing — it still needs hybrid RAG retrieval, deterministic citation verification, Supabase JWT auth, and durable Postgres persistence.
- **Target AI Engineering stack:**
  - **Database & Vector Store:** PostgreSQL 16 + `pgvector` (HNSW cosine index) + PostgreSQL full-text search (`tsvector` + GIN) managed via SQLAlchemy 2.0 async and `backend/alembic/`. Use local Docker (`pgvector/pgvector:pg16`) for offline dev and Supabase (Postgres + Auth + private PDF bucket) for hosted deployment.
  - **Parsing & Embeddings:** `docling-parse` / `docling` (already prototyped in `backend/filing_demo.py` on `APPLE_2022_10K.pdf`) + OpenAI-compatible embeddings (`http://127.0.0.1:1234/v1` via LM Studio locally, or cloud OpenAI-compatible in prod).
  - **Orchestration & Grounding:** LangGraph `StateGraph` (`parse_filters -> retrieve -> generate_cited -> verify_citations -> END` or explicit refusal/partial-answer routing) with deterministic server-side citation ID validation.
  - **Frontend & Ops:** React + Vite + TypeScript in `frontend/`, `ruff` + `pytest` quality gates, LangSmith/Langfuse tracing, Docker Compose (`docker-compose.yml`), and Render (`render.yml`).
- **Pilot corpus (`backend/database/raw-files/`):** 53 PDFs across 14 companies — 14 files for 2021, 17 for 2022, 21 for 2023, and 1 Walmart filing for 2024 (10-Ks, 10-Qs, 8-Ks, annual reports, earnings releases; no 2025 files). Use the verified inventory for coverage. The pilot includes 37 eligible filings (31 10-Ks and 6 10-Qs). Use all ten questions in the brief as benchmarks, including cases where only partial evidence is available.

## Implementation sequence

### 1. Establish the baseline, filing inventory, and project cleanup

- [x] Run `uv sync --locked` and `uv run pytest` from the project root. Record failures before changing the application.
- [x] Inventory all 53 source PDFs by company, fiscal period, form, relative path, and content hash. Normalize company aliases such as the misspelled Activision Blizzard prefix while preserving source filenames.
- [x] Record pilot eligibility and coverage by company, year, and form. Distinguish a fiscal year from the document date. Verify ambiguous metadata against the filing.
- [x] Replace the starter project name with `sales-assist-bravo` in `pyproject.toml`, `docker-compose.yml`, and `render.yml`. Align the package, entry point, and tracing project name. Use Bravo Capital Document Copilot as the product name.
- [x] Set `requires-python` to `>=3.12`. Add `sqlalchemy[asyncio]` (2.0), `alembic`, `psycopg[binary]`, `pgvector`, `supabase`, and `docling-parse`. Add Ruff to the development dependencies. Regenerate `uv.lock` and verify `uv sync --locked`.
- [x] Extend `app/config.py` with `database_url`, `embedding_model`, `embedding_dimensions`, and Supabase settings for the project URL, authentication, and private PDF bucket. Align Render environment variables with these settings. Test local defaults, positive dimensions, secret masking, and startup failure for missing production configuration.
- [x] Raise `ChatRequest.message` in `app/models.py` from 100 to 4,000 characters. Update the field description and test acceptance of 4,000 characters, rejection of 4,001, blank input, and a full benchmark question through `/chat`.

**Step 1 verification:** `uv sync --locked` succeeded; `uv run ruff check .` passed; `uv run pytest` passed (66 tests). The first Ruff run exposed existing lint issues and Python 3.12-incompatible generic syntax; these were corrected before the final clean run. Pytest reports four upstream `slowapi` deprecation warnings.
- **Done when** the inventory is verified, locked sync succeeds, production validation is tested, and both `uv run ruff check .` and `uv run pytest` pass.

The [yearly CSVs](../../backend/database/csv/) list the source PDFs. The single-PDF demo in `backend/filing_demo.py` demonstrates physical page extraction and in-memory SQLite FTS5 lookup. The application uses PostgreSQL 16 for persistent passage storage and retrieval.

### 2. Define PostgreSQL + `pgvector` storage and the citation contract

- [x] Add and verify the local Docker `pgvector/pgvector:pg16` development service. Add the Supabase settings and private PDF signing integration for hosted use; actual hosted resource provisioning is deferred until a project/account is selected.
- [x] Initialize `backend/alembic/` async migrations with tables for `users`, `source_documents` (versioned by SHA-256 + form/fiscal period), `document_passages` (`Vector(...)` HNSW cosine index + `tsvector` GIN index + 1-based `pdf_page` + optional `printed_page_label`), `chat_threads`, `chat_messages`, and `message_citations` (binding each claim to a `passage_id`, document version, 1-based PDF page, and verbatim excerpt).
- [x] Define the citation contract in the schema and response models. Each `message_citations` entry ties a claim to a real `passage_id`, its document version, a physical `pdf_page >= 1`, and a verbatim excerpt. Keep the printed page label separate. Test mismatched versions, pages, and passages.
- [x] Enforce server-side ownership on `chat_threads`, `chat_messages`, and `message_citations` so persisted citations resolve directly from normalized DB records (never dropped from API responses).
- **Done when** `alembic upgrade head` works on a fresh database and a saved citation resolves to the exact passage and 1-based PDF page after a server restart.

**Step 2 verification:** Schema, Alembic migration (`0001`), citation validation/ownership repository, private PDF URL signing, and test/tracing isolation are in place. Offline migration SQL checks, citation validation/path-signing unit checks, and isolated settings/agent/API tests pass via `uv run ruff check .` and `uv run pytest` (with `test_persisted_history_and_isolation` skipped unless `BRAVO_TEST_DATABASE_URL` points to a running PostgreSQL + `pgvector` database). Four upstream `slowapi` deprecation warnings remain. Hosted Supabase resources were not created.

### 3. Extract, chunk, and index the pilot filings

- [x] Generalize the `docling-parse` pipeline from `backend/filing_demo.py` into a repeatable, idempotent ingestion CLI that walks `backend/database/raw-files/` year folders, extracts page text, section headings, and tables (preserving headers, periods, and units), and keeps physical 1-based PDF page boundaries in `backend/database/markdowns/`.
- [x] Implement section/page-aware chunking (each passage stays bound to its physical PDF page) and batch embedding generation via the configured OpenAI-compatible endpoint (`LM Studio` locally / cloud endpoint in prod).
- [x] Use SHA-256 content checksums for idempotent upserts, log extraction failures by file/page, and write passages and vectors to PostgreSQL. Store the embedding model and dimensions. Publish an index version only after the complete import succeeds for that document.
- **Done when** re-running ingestion creates zero duplicates, an interrupted run resumes cleanly, and sampled narrative + table passages match their physical PDF pages.

**Step 3 verification:** Implemented `app/ingestion/` (`inventory.py`, `extractor.py`, `chunker.py`, `embedder.py`, `pipeline.py`, `__main__.py`) and `tests/test_ingestion.py`. `python -m app.ingestion --extract-only` extracted all 37 eligible `10-K`/`10-Q` filings (4,819 pages) to `backend/database/markdowns/` with `0` failures. Live NVIDIA NIM (`nvidia/nemotron-3.5-embed-1b`, `768` dims) + Supabase ingestion published `2023/APPLE_2023Q3_10Q.pdf` (`189` chunks) and `2022/APPLE_2022_10K.pdf` (`512` chunks), skipped the already-published filing cleanly on re-run, and passed `test_live_ingestion_idempotency_and_resume` (interrupted mid-document resume with zero duplicates). Run `.venv/bin/python -m app.ingestion --batch-size 64` to ingest the remaining 35 eligible filings.

### 4. Build the hybrid retrieval engine (`pgvector` + FTS + RRF)

- [x] Apply the same strict `company`, `fiscal_year`, `form_type`, and `section` filters to both searches before ranking. Resolve aliases and tickers. Report requests for excluded forms such as 8-Ks as outside pilot coverage. Embed the question with the same model and dimensions as the indexed passages.
- [x] Combine `pgvector` cosine similarity search (semantic concepts/risk disclosures) with PostgreSQL `tsvector` lexical search (exact financial line items, metrics, tickers) via **Reciprocal Rank Fusion (RRF)** and optional neighbor-passage expansion.
- [x] Support multi-company / multi-year comparison retrieval (e.g., Apple 2021–2025 or Apple vs. NVIDIA) and return structured gap metadata whenever a requested company, year, or form is absent.
- **Done when** Apple revenue-mix and Microsoft Azure/AI risk questions return the manually verified supporting PDF pages, and an Apple FY2025 query explicitly flags the missing year.

**Step 4 verification:** Implemented `app/retrieval/` (`filters.py`, `search.py`) and `tests/test_retrieval.py`. Unit tests verify alias/ticker resolution, multi-year/multi-company slicing, excluded-form/absent-company short-circuits, and RRF fusion. Live retrieval against Supabase + NVIDIA NIM (`nvidia/nemotron-3.5-embed-1b`) returned `2022/APPLE_2022_10K.pdf` `pdf_page=24` (`"205,489"` revenue-mix table) in top hits and explicitly flagged `("Apple", 2025)` in `gaps.missing_periods`. (Live Microsoft retrieval verification depends on ingesting `MICROSOFT_*.pdf`.)

### 5. Wire LangGraph grounded generation, verification, and refusal

- [x] Upgrade `app/agent.py` `StateGraph` (`parse_filters -> retrieve -> generate_cited -> verify_citations -> END`) using retrieved passages with server-generated IDs as the sole evidence source, and conversation history strictly for resolving follow-ups.
- [x] Enforce deterministic server-side citation grounding: resolve each retrieved ID against the ingested passage, confirm its document version and 1-based physical page, verify the exact excerpt and claim support, attach filing metadata (`company`, `form`, `fiscal_year`, `pdf_page`, `excerpt`, PDF source link), and reject fabricated citations before returning.
- [x] Add an explicit evidence-gap / partial-answer fallback (and apply the exact same grounding contract to `fallback_model` retries). For calculated YoY deltas/margins, display exact inputs, units, and cited periods; keep stock recommendations and outside data strictly out of scope.
- **Done when** an analyst can verify every factual claim in the response, and invalid citation IDs, unsupported causal claims, or model errors never leak unverified text.

**Step 5 verification:** Hardened `app/ingestion/embedder.py` (single retry loop, host-aware remote key requirement, parameter-specific `BadRequestError` fallback, and input validation). Upgraded `app/agent.py` with 3-way `parse_filters` routing (`general` stating live DB coverage, `out_of_scope` refusal, `filing` -> `retrieve -> generate_cited -> verify_citations -> END`), `ContextVar` session scoping, `found: false` / empty-hit not-found response, deterministic citation verification via `citations.py`, and error-hint fallback retry. Added `GET /coverage`, multi-turn cache scoping `(thread_id, history)`, and `502` error logging in `app/main.py`. Live `/chat` test against Supabase + NVIDIA NIM (`qwen/qwen4-35b-a3b`) returned HTTP `200` with `6` verified citations from `APPLE_2022_10K.pdf` (`pdf_page=24` and `40`), and `DeepCoder` verified `113 passed, 3 skipped` unit/API tests after the 3-way routing & `/coverage` updates.

### 6. Add Supabase auth, private thread persistence, and safe caching

- [ ] Configure Supabase email auth restricted to Bravo analyst email addresses and add FastAPI JWT bearer-token verification (`CurrentUser` dependency) on all chat, thread, and filing endpoints.
- [ ] Persist `chat_threads`, `chat_messages`, and `message_citations` under `user_id` (`GET/POST/DELETE /threads`, `GET /threads/{id}/messages`), deriving `user_id` from the verified Supabase JWT. Check ownership on each thread, message, and citation lookup and authorize each PDF request before granting private file access.
- [ ] Scope `app/cache.py` keys by `(user_id, thread_id, active_filters, index_version)` — or bypass cache for multi-turn state — and ensure cache hits preserve full citation payloads and never leak data across users.
- **Done when** an analyst resumes a cited conversation after a server restart and a second authenticated user receives `404`/`403` and zero cache bleed.

### 7. Build the analyst browser workflow (`frontend/`)

- [x] Scaffold a clean React + TypeScript + Vite SPA in `frontend/` with local thread sidebar (create/select/delete), multi-turn chat, loading/retryable error states, explicit partial-coverage banners, and live `/coverage` display (`Supabase login` deferred to Step 6).
- [~] Render interactive inline citations (`[1]`, `[2]`) that open the exact underlying passage and verbatim excerpt in a right-hand evidence panel while keeping the answer visible (`#page=N` signed PDF link opens once Step 6 auth/persistence is wired).
- [x] Match the API’s 4,000-character limit in the chat composer (`MAX_CHARS = 4000`).
- **Done when** a signed-in user asks a full multi-part question from `client-breif.md`, inspects its cited passage and PDF page, and reloads the thread from history.

### 8. Write automated tests & run RAG benchmark evaluations

- [ ] Create a benchmark evaluation set (`tests/evals/`) covering all 10 analyst questions in `client-breif.md` plus out-of-scope, missing-year (e.g., 2025), absent-issuer, and unsupported-causal prompts.
- [ ] Expand `pytest` unit + integration coverage across ingestion idempotency, hybrid RRF retrieval, metadata filtering, deterministic citation validation, thread ownership isolation, cache isolation, and API endpoints (`>= 80%` meaningful path coverage, zero skipped core contracts).
- [ ] Run automated retrieval + answer-faithfulness checks (recording retrieval misses vs. wrong answers vs. wrong page numbers separately) and fix any grounding or privacy failures before deployment.
- **Done when** `uv run ruff check .`, `uv run pytest`, frontend `tsc && vite build`, and the benchmark evaluation suite all pass with verified page citations.

### 9. Containerize, observe, and deploy to production

- [ ] Update `Dockerfile`, `docker-compose.yml` (API + local `pgvector` for dev), and `render.yml` (FastAPI backend + Vite frontend + Supabase Postgres/Storage + hosted model endpoint), running `alembic upgrade head` and ingestion as explicit release steps.
- [ ] Wire observability (LangSmith / Langfuse traces for retrieval latency, token budget/cost, model fallback rate, and citation failures) and verify routine logs redact analyst prompts and filing excerpts (`app/security.py` + `app/monitoring.py`).
- [ ] Write a clean `README.md` documenting architecture, local setup, ingestion, testing, and deployment/backup/restore drills.
- **Done when** a live deployed instance passes an end-to-end signed-in question-to-PDF smoke test and a DB restore recovers both conversations and citations.

### 10. Pilot validation & portfolio sign-off

- [ ] **Client pilot gate:** Run the 5-analyst 1-week pilot against representative filing-intake tasks, track citation corrections/gaps, and validate the target `>= 3 hours/analyst/week` time savings before expanding EDGAR 2020–2025 S&P 500 coverage.
- [ ] **Engineering & portfolio release gate:** Commit clean atomic milestones to Git, verify zero secrets or unpinned bloat, publish the live demo URL + evaluation metrics summary, and document every retrieval/grounding trade-off for technical interviews.
