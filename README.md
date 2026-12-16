# Bravo Capital Document Copilot

An internal SEC filing research copilot for equity research analysts. Analysts ask plain-English multi-part questions across curated **10-K** and **10-Q** filings, get **claim-level verified citations** (`[1]`, `[2]`) tied to exact physical PDF pages and verbatim excerpts, and run **deterministic Python financial analysis** backed by live SEC EDGAR XBRL data.

> **Demo Status:** Authentication is intentionally not integrated so anyone can clone and run the app quickly with their own keys; for that reason, the public hosted URL is deactivated to protect API quotas. Follow the Docker or Local Quickstart below to run it yourself.

---

## Key Capabilities

- **5-Route LangGraph Planner (`app/agent.py`, `app/planner.py`):**
  Routes queries cleanly across `general`, `out_of_scope`, `filing` (decomposed into up to 4 focused `sub_queries`), `analysis`, and `hybrid` (quantitative math + qualitative filing drivers). Fast simple turns use `FALLBACK_MODEL` while multi-part/complex queries escalate to `OPENAI_MODEL`.
- **Hybrid Retrieval + RRF (`app/retrieval/search.py`, `app/retrieval/filters.py`):**
  Combines `pgvector` HNSW cosine similarity and PostgreSQL `tsvector` GIN full-text search via **Reciprocal Rank Fusion (RRF)** with balanced multi-query interleaving (`retrieve_many`), `passage_index ± 1` neighbor context, and strict metadata filtering (`company`, `fiscal_year`, `form_type`, `section`).
- **Deterministic Citation Verification (`app/database/citations.py`):**
  Binds every inline citation (`[1]`, `[2]`) to a real `passage_id`, SHA-256 `document_version`, 1-based `pdf_page`, and server-resolved passage evidence before returning a response, with automatic error-hint retry on fallback.
- **Python-Owned Financial Analysis & SEC EDGAR XBRL (`app/analysis.py`):**
  Models select tools/methods; Python owns every number. Supports multi-company/multi-year comparisons (`2–10` figures), CAGR, `linear` and `compound` next-year projections (`edgar_figures` across SEC EDGAR companyfacts), single-product table extraction (`product_sales`), and reconciled product-mix share calculations (`sales_mix`).
- **Guardrails, Security & Coverage Transparency (`app/security.py`):**
  Rejects prompt injection, redacts PII on input/output, refuses stock picks / price predictions / unproven causal claims, and explicitly reports missing companies, periods, or excluded forms (`8-K`).
- **3-Pane Analyst UI (`frontend/`):**
  React + TypeScript + Vite workspace with a thread sidebar, live `/coverage` panel, clickable `[1]` citation pills, `[SEC N]` EDGAR links, coverage gap banners, and a right-hand source evidence drawer.

---

## Architecture

```mermaid
flowchart TB
    subgraph ING["1. Offline Ingestion"]
        direction LR
        PDF["Raw SEC PDFs"] --> INV["inventory.py<br/>Metadata + SHA-256"]
        INV --> EXT["extractor.py<br/>docling-parse (pdf_page >= 1)"]
        EXT --> CHK["chunker.py<br/>Page-Bound + Atomic Tables"]
        CHK --> EMB["embedder.py<br/>768-dim Embeddings"]
    end

    EMB --> DB[("PostgreSQL 16 + pgvector<br/>source_documents + document_passages")]

    subgraph QRY["2. Online Routing, Retrieval & Grounded Verification"]
        direction LR
        Q["Analyst Question"] --> PF["Planner / Router<br/>(5-Way Route + Sub-Queries)"]
        PF -- "general / coverage" --> GEN_R["Natural Reply + DB Coverage"]
        PF -- "out_of_scope" --> REF_R["Polite Refusal"]
        PF -- "filing (1..4 sub-queries)" --> RET["Hybrid Retrieval<br/>pgvector + tsvector + RRF"]
        RET -- "reconciled product mix" --> MIX["Python sales_mix()"]
        MIX --> RES["ChatResponse + Citations + SEC Sources"]
        RET -- "hits" --> GEN["generate_cited"]
        GEN --> VER["verify_citations<br/>(Deterministic Gate + Fallback Retry)"]
        VER --> RES
    end

    DB --> RET

    subgraph ANA["3. Quantitative SEC Analysis & Hybrid Bridge"]
        direction TB
        PLAN["AnalysisPlan (Primary LLM)"] --> SRC{"Data source?"}
        SRC -- "Product table" --> RET
        SRC -- "Annual GAAP totals" --> WEB["SEC EDGAR XBRL (edgar_figures)"]
        WEB --> CALC["Python calculate() / Forecast Method"]
        CALC -- "pure analysis" --> RES
        CALC -- "hybrid" --> RET
    end

    PF -. "analysis / hybrid" .-> PLAN
```

For full design details, see [workplan/docs/rag-architecture.md](workplan/docs/rag-architecture.md).

---

## Tech Stack

- **Backend:** Python 3.12+, FastAPI, LangGraph, LangChain (`langchain-openai`), Pydantic v2, SQLAlchemy 2.0 (async), Alembic, SlowAPI, LangSmith
- **Database & Search:** PostgreSQL 16 + `pgvector` (HNSW cosine) + `tsvector` (GIN FTS)
- **PDF Ingestion:** `docling-parse` (physical page-bound extraction & Markdown table preservation)
- **Models (OpenAI-compatible / NVIDIA NIM):**
  - Primary synthesis & complex planning: `qwen/qwen4-35b-a3b`
  - Fast routing & fallback retry: `nvidia/nemotron-3.5-lightning-30b-a3b`
  - Forecast method selection: `nvidia/nemotron-3-ultra-550b-a55b`
  - Embeddings: `nvidia/nemotron-3.5-embed-1b` (`768` dimensions)
- **Frontend:** React 19, TypeScript, Vite, `oxlint`
- **Deployment Config:** Docker (`Dockerfile`), Docker Compose (`docker-compose.yml`), Render (`render.yml`)

---

## Indexed Pilot Corpus & Current Status

- **Indexed filings:** `37` eligible `10-K` and `10-Q` filings (out of `53` source PDFs) across **14 companies**:
  `Activision Blizzard (ATVI)`, `Adobe (ADBE)`, `AMD`, `Apple (AAPL)`, `Boeing (BA)`, `Coca-Cola (KO)`, `Costco (COST)`, `eBay (EBAY)`, `Intel (INTC)`, `Microsoft (MSFT)`, `Netflix (NFLX)`, `Oracle (ORCL)`, `Verizon (VZ)`, `Walmart (WMT)`.
- **Live SEC EDGAR fallback:** Quantitative analysis (`compare`, `cagr`, `forecast`) queries live SEC EDGAR XBRL companyfacts for any public US company (including issuers outside local coverage such as `TSLA`).
- **Auth & persistent DB threads (Step 6 — pending):** Thread ownership repository (`app/database/repository.py`) and signed PDF URL generation (`app/storage.py`) are built and unit-tested; wiring Supabase JWT auth and DB-backed `/threads` into `app/main.py` and `frontend/` is the next milestone (currently threads use browser `localStorage` and server `ResponseCache`).

---

## Local Quickstart

### 1. Prerequisites
- Python `3.12+` with `uv` (or `.venv`)
- Node.js `22+` / `24+` with `npm`
- PostgreSQL 16 with `pgvector` (run `docker compose up -d db` or point `DATABASE_URL` to Supabase)

### 2. Configure Environment
```bash
cp .env.example .env
```
Fill in `DATABASE_URL`, `OPENAI_API_KEY`, `EMBEDDING_API_KEY`, `SEC_USER_AGENT`, and optional `LANGSMITH_API_KEY` in `.env`.

### 3. Install Dependencies & Migrate Database
```bash
uv sync --locked
.venv/bin/alembic -c backend/alembic.ini upgrade head
```
*(Optional — run idempotent filing ingestion if setting up a fresh database):*
```bash
.venv/bin/python -m app.ingestion --batch-size 64
```

### 4. Start Backend & Frontend (Localhost)
**Terminal 1 — FastAPI API (`http://127.0.0.1:8000`):**
```bash
.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Vite Dev Server (`frontend/`):**
```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

### 5. Docker (Backend API + pgvector Database)
`docker-compose.yml` packages the FastAPI backend (`api`) and PostgreSQL 16 + `pgvector` (`db`); run the Vite frontend separately via `npm --prefix frontend run dev`.
```bash
# Start Postgres + build & start the FastAPI API container
docker compose up -d --build
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | API liveness and environment metadata |
| `GET` | `/coverage` | Published companies, tickers, fiscal years, and forms in Postgres |
| `GET` | `/cache/stats` | In-memory cache hit/miss metrics |
| `GET` | `/metrics` | Request latency, error rate, and token counters |
| `POST` | `/chat` | Routed RAG + quantitative analysis with citations & SEC sources |

---

## Quality & Testing

```bash
# Backend lint & diff checks
.venv/bin/ruff check .
git diff --check

# Offline unit & API test suite (live DB/LLM tests skipped unless env-configured)
.venv/bin/pytest -q

# Optional live router / DB integration checks
BRAVO_LIVE_ROUTER_TEST=1 .venv/bin/pytest tests/test_agent.py -k test_live_tesla_forecast_routing -s

# Frontend lint & production build
npm --prefix frontend run lint
npm --prefix frontend run build
```

---

## Repository Structure

```text
app/
├── main.py                # FastAPI app, lifespan, rate limiting, /chat & /coverage
├── agent.py               # Bounded LangGraph StateGraph & execution nodes
├── planner.py             # Prompts, routing heuristics, JSON & filter parsers
├── analysis.py            # AnalysisPlan, SEC EDGAR XBRL, calculate(), sales_mix()
├── config.py              # Pydantic Settings & validation
├── models.py              # API request/response & citation Pydantic schemas
├── cache.py               # Thread-safe TTL ResponseCache
├── monitoring.py          # Structured JSON logging & request metrics
├── security.py            # Injection filter & PII redaction pipeline
├── storage.py             # Supabase private PDF signed URL helper
├── database/              # SQLAlchemy tables, citation gate, thread repository
├── ingestion/             # PDF inventory, docling-parse extractor, chunker, embedder
└── retrieval/             # Filter normalization, coverage gaps, hybrid RRF retriever
backend/
├── alembic/               # Async PostgreSQL + pgvector migrations
└── database/raw-files/    # Curated SEC pilot filings
frontend/
└── src/                   # React + TypeScript + Vite 3-pane analyst UI
tests/                     # Unit, API, retrieval, ingestion, database & agent tests
workplan/docs/             # Architecture & step-by-step build documentation
```
