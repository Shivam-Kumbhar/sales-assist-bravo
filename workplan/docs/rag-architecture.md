# Bravo Capital Document Copilot — RAG Architecture

## End-to-End Flow

```mermaid
flowchart TB
    subgraph ING["1. Offline Ingestion (Steps 2-3 — Implemented)"]
        direction LR
        PDF["Raw SEC PDFs"] --> INV["inventory.py<br/>Metadata + SHA-256"]
        INV --> EXT["extractor.py<br/>docling-parse (pdf_page >= 1)"]
        EXT --> MD["Markdowns<br/>(backend/database/markdowns/)"]
        EXT --> CHK["chunker.py<br/>Page-Bound + Atomic Tables"]
        CHK --> EMB["embedder.py<br/>NVIDIA NIM 768-dim"]
    end

    EMB --> DB[("Supabase PostgreSQL<br/>source_documents + document_passages")]

    subgraph QRY["2. Online Bounded Workflow RAG & Verification (Steps 4-5 Implemented; Step 6 Auth Pending)"]
        direction LR
        Q["Analyst Question"] --> PF["parse_filters<br/>(Fast LLM 3-way router + filter extraction)"]
        PF -- "general / help / coverage" --> GEN_R["Natural Reply + DB Coverage<br/>(END)"]
        PF -- "out_of_scope" --> REF_R["Polite Refusal<br/>(END)"]
        PF -- "filing" --> RET["Hybrid Retrieval<br/>pgvector HNSW + tsvector GIN + RRF"]
        RET -- "no hits" --> NF_R["Sorry, database lacks info<br/>(END)"]
        RET -- "hits" --> GEN["generate_cited<br/>(Heavy Model: qwen/qwen4-35b-a3b)"]
        GEN --> VER["verify_citations<br/>(Python gate + error-hint fallback)"]
        VER -- "found: false" --> NF_R
        VER -- "verified" --> RES["ChatResponse + Citations<br/>(Step 6: + #page=N PDF Link)"]
    end

    DB --> RET

    subgraph ANA["3. Web Search and Financial Analysis (Proposed)"]
        direction TB
        LOOKUP["Current LLM decides what information is needed"] --> WEB["Web search finds original sources"]
        WEB --> CHECK{"Enough verified data?"}
        CHECK -- "No" --> MISSING["Explain which data is missing"]
        CHECK -- "Yes" --> MATH{"What kind of calculation?"}
        MATH -- "Simple comparison or percentage change" --> PY["Python calculates the result"]
        MATH -- "Complex calculation or forecast" --> BIG["Separate, larger NVIDIA model chooses the method"]
        BIG --> RUN["Python runs the chosen method"]
        RUN --> RESULT["Return the result, method, and assumptions"]
        PY --> ANSWER["Current LLM explains the result and cites the sources"]
        RESULT --> ANSWER
    end

    PF -. "proposed analysis route" .-> LOOKUP
    ANSWER -.-> RES
```

---

## 1. Ingestion & Storage (Implemented — Steps 2 & 3)

| Stage | Module | Behavior |
| --- | --- | --- |
| **Discovery & Metadata** | `app/ingestion/inventory.py` | Walks `backend/database/raw-files/`, normalizes company/ticker aliases (e.g. `ACTIVSIONBLIZZARD` → `Activision Blizzard` / `ATVI`), separates `fiscal_year` from cover `document_date`, computes SHA-256, and filters to `10-K`/`10-Q` (`37` eligible of `53` PDFs). |
| **Page Extraction** | `app/ingestion/extractor.py` | Uses `docling-parse` page-by-page (`pdf_page >= 1`), captures `printed_page_label` and section headings, converts multi-column tables to Markdown preserving headers/units, and writes page-marked files to `backend/database/markdowns/`. |
| **Chunking** | `app/ingestion/chunker.py` | **Page-Bound, Section-Aware Recursive Chunking**: never crosses a `pdf_page` boundary, keeps financial tables atomic (repeating headers if split), and splits narrative into `<= 1600` chars (`~400` tokens) with `200`-char same-page/same-section overlap. |
| **Batch Embedding** | `app/ingestion/embedder.py` | Calls NVIDIA NIM (`nvidia/nemotron-3.5-embed-1b`, `768` dims, `input_type="passage"`, `truncate="END"`) in batches with retry/backoff and dimension validation. |
| **Idempotent Upsert** | `app/ingestion/pipeline.py` | Skips already-published `sha256` filings, commits passage batches under `is_published = false` for mid-run resume, and sets `is_published = true` only after all pages/chunks succeed. |

### Database Tables (`app/database/schema_v1.py`)

- **`source_documents`**: Filing metadata, `sha256` (unique), `embedding_model`, `embedding_dimensions = 768`, `index_version`, `is_published`.
- **`document_passages`**: `document_id`, `passage_index`, `pdf_page >= 1`, `printed_page_label`, `section`, verbatim `content`, `checksum`, `embedding` (`VECTOR(768)` + HNSW cosine index `ix_passages_embedding`), and persisted `search_vector` (`TSVECTOR` + GIN index `ix_passages_search`).
- **`chat_threads` / `chat_messages` / `message_citations`**: User-owned history with composite foreign keys binding every citation to `(document_id, document_version)` and `(passage_id, document_id, pdf_page)`.

---

## 2. Retrieval, Grounded Generation & UI (Implemented — Steps 4, 5 & Partial Step 7)

1. **3-Way Intent Routing & Filter Parsing — Fast Model (Step 5)**:
   - `parse_filters` (`app/agent.py`) queries `get_coverage()` (`fetch_published_coverage`) and uses `self.fast_llm` (`nvidia/nemotron-3.5-lightning-30b-a3b` / `FALLBACK_MODEL`) to route every query:
     - **`general`**: Greetings, thanks, help, or coverage questions → natural reply stating all indexed companies, years, and forms (`END`).
     - **`out_of_scope`**: Stock picks, buy/sell/hold advice, external news → polite refusal (`END`).
     - **`filing`**: Extracts `company`/ticker aliases, `fiscal_years`, `form_types`, and `sections`, resolving multi-turn pronouns from history.
2. **Hybrid Search + RRF (Step 4)**:
   - Applies identical metadata filters (`is_published = true`, `company`, `fiscal_year`, `form_type`, `section`) to both legs:
     - **Semantic**: `pgvector` cosine distance (`embedding <=> query_vector`, embedded with `input_type="query"`).
     - **Lexical**: PostgreSQL `tsvector` (`search_vector @@ websearch_to_tsquery('english', ...)`).
   - Merges ranks 1:1 via **Reciprocal Rank Fusion (RRF)**: `score = 1 / (60 + rank_semantic) + 1 / (60 + rank_lexical)`, with batched `passage_index ± 1` neighbor expansion.
   - Short-circuits empty coverage or absent forms (`8-K`) and returns *"Sorry, my database doesn't have information matching that request."* when no matching evidence exists.
3. **Grounded Generation & Deterministic Citation Gate — Heavy Model + Python (Step 5)**:
   - `generate_cited` uses `self.primary_llm` (`qwen/qwen4-35b-a3b`) with `enable_thinking: False` on NVIDIA NIM.
   - `verify_citations` enforces `validate_citation` / `resolve_citation` (`app/database/citations.py`), accepts `{"found": false}` as a clean not-found reply, and retries once via `try_fallback` with the exact verification error hint if needed.
4. **API & Frontend (Step 5 + Partial Step 7)**:
   - `app/main.py` exposes `GET /coverage` and `POST /chat` (multi-turn cache key `json.dumps([thread_id, history])`, preserving citations on cache hits and logging `502` error details).
   - `frontend/` (React + TypeScript + Vite) renders the 3-pane UI: sidebar threads + live `/coverage` panel, chat with clickable `[1]`/`[2]` pills and 4,000-char composer, and right evidence drawer.
5. **Auth, DB History Persistence & Signed PDFs (Pending — Step 6)**:
   - `app/database/repository.py` and `app/storage.py` (`signed_citation_pdf`) are built and tested; wiring Supabase JWT auth, `/threads` persistence, and `#page=N` PDF links in `/chat` and `frontend/` remains for Step 6.
