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
        Q["Analyst Question"] --> PF["Planner / Router<br/>(Intent + Sub-Query Decomposition)"]
        PF -- "general / help / coverage" --> GEN_R["Natural Reply + DB Coverage<br/>(END)"]
        PF -- "out_of_scope" --> REF_R["Polite Refusal<br/>(END)"]
        PF -- "filing (1 or more sub-queries)" --> RET["Hybrid Retrieval<br/>pgvector HNSW + tsvector GIN + RRF"]
        RET -- "no hits" --> NF_R["Coverage notes plus any verified calculation<br/>(END)"]
        RET -- "reconciled product mix" --> MIX["Python shares and percentage-point shifts"]
        MIX --> RES
        RET -- "hits" --> GEN["generate_cited<br/>(Heavy Model: qwen/qwen4-35b-a3b)"]
        GEN --> VER["verify_citations<br/>(Python gate + error-hint fallback)"]
        VER -- "found: false" --> NF_R
        VER -- "verified" --> RES["ChatResponse + Citations<br/>(Step 6: + #page=N PDF Link)"]
    end

    DB --> RET

    subgraph ANA["3. Quantitative SEC Analysis & Hybrid Synthesis (Implemented)"]
        direction TB
        LOOKUP["Planner / LLM decides data & method needed"] --> SRC{"Data source?"}
        SRC -- "Product / segment filings" --> RET
        SRC -- "Annual GAAP totals" --> WEB["SEC EDGAR XBRL (edgar_figures)"]
        RET --> CHECK{"Enough verified data?"}
        WEB --> CHECK
        CHECK -- "No" --> MISSING["Explain missing data or fall back to filing RAG"]
        CHECK -- "Yes" --> MATH{"What kind of calculation?"}
        MATH -- "Compare or CAGR" --> PY["Python calculates the result"]
        MATH -- "Forecast" --> BIG["Explicit method or analysis_llm picks linear/compound"]
        BIG --> RUN["Python runs calculate()"]
        RUN --> RESULT["Return result, method, and assumptions"]
        PY --> ANSWER["Pure analysis returns the result. Hybrid appends cited narrative"]
        RESULT --> ANSWER
    end

    PF -. "analysis or hybrid (filing + math)" .-> LOOKUP
    ANSWER -- "pure analysis" --> RES
    ANSWER -- "hybrid" --> RET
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

## 2. Retrieval, Grounded Generation, Analysis & UI (Implemented — Steps 4, 5 & Partial Step 7)

1. **Planner & Sub-Query Decomposition (`_parse_filters` in `app/agent.py`)**:
   - Reuses nonempty published coverage and exact company/year/form tuples for 30 seconds per agent. Concurrent refreshes share a lock. Caller-supplied database sessions bypass this cache. The router uses `fallback_llm` (`FALLBACK_MODEL`) for fast simple turns and escalates complex/multi-part questions to `primary_llm`:
     - **`general`**: Greetings, thanks, help, or coverage questions → natural reply stating all indexed companies, years, and forms (`END`).
     - **`out_of_scope`**: Stock picks, buy/sell/hold advice, stock price targets/predictions, external news → polite refusal (`END`).
     - **`analysis`**: Pure quantitative SEC comparisons, CAGR, or next-year forecasts over annual GAAP totals (`edgar_figures`) or a single product table (`product_sales`). Segment and multi-product calculations fall back to filing research on `needs_filing`, incompatible plans or unverifiable product rows.
     - **`hybrid`**: Separates annual comparisons, CAGR or forecasts from explanations and risks. Python retains the verified calculation and sources, then appends the cited narrative or a coverage note. EDGAR issuer lookups run concurrently in plan order. Annual 10-K flows tagged FY or Q4 must still span 350–380 days and pass filing-date, accession and uniqueness checks.
     - **`filing`**: Extracts 1–4 focused `sub_queries` (`company`/ticker aliases, `fiscal_years`, `form_types`, `sections`), resolving multi-turn pronouns from history. Section filters come from the question. On follow-ups, the calculation planner receives prior user questions and resolved intent without previous assistant answers. For product mix, when a retrieved table reconciles across the covered years, `sales_mix` computes each category share and its change in percentage points with a citation to the table.
2. **Hybrid Search + RRF (`app/retrieval/search.py`)**:
   - Applies identical metadata filters (`is_published = true`, `company`, `fiscal_year`, `form_type`, `section`) to both legs:
     - **Semantic**: `pgvector` cosine distance (`embedding <=> query_vector`, embedded with `input_type="query"`).
     - **Lexical**: PostgreSQL `tsvector` (`search_vector @@ websearch_to_tsquery('english', ...)`).
   - Merges ranks 1:1 via **Reciprocal Rank Fusion (RRF)**: `score = 1 / (60 + rank_semantic) + 1 / (60 + rank_lexical)`, with batched `passage_index ± 1` neighbor expansion.
   - A SQL `UNION ALL` batches semantic and lexical rankings across company/year slices per query. Round-robin selection balances the slices before the final hit limit. Neighboring passages and same-page financial headers retain their own page and citation IDs. They follow ranked hits within a shared 8,000-character budget, excluding repeated passage IDs. An unambiguous year header on the same document page supplies column order for split rows.
   - `retrieve_many` embeds multi-part sub-queries in a single batch, balances hits round-robin via `interleave_passages`, and merges `CoverageGap` warnings; short-circuits empty coverage or absent forms (`8-K`).
3. **Grounded Generation, Analysis & Citation Gate — Heavy Model + Python (`app/agent.py` & `app/analysis.py`)**:
   - `generate_cited` uses `self.primary_llm` (`qwen/qwen4-35b-a3b`) with `enable_thinking: False` on NVIDIA NIM.
   - `verify_citations` checks inline labels, SEC indices and any model-supplied excerpts against the selected page-bound passages. It uses `validate_citation` / batched `resolve_citations` (`app/database/citations.py`), preserves SEC `web_sources`, accepts `{"found": false}` cleanly (keeping verified hybrid math if present), and retries once via `try_fallback` with the exact verification error hint if needed.
   - Forecast projections honor explicit user method (`linear` / `compound` / `cagr`) or consult `analysis_llm` with a 10-second deadline, normalized parsing and `primary_llm` backup, while Python owns all math in `calculate()`.
4. **API & Frontend (Step 5 + Partial Step 7)**:
   - `app/main.py` exposes `GET /coverage` and `POST /chat` (multi-turn cache key `json.dumps([thread_id, history])`, preserving citations on cache hits and logging `502` error details).
   - `frontend/` (React + TypeScript + Vite) renders the 3-pane UI: sidebar threads + live `/coverage` panel, chat with clickable `[1]`/`[2]` pills and 4,000-char composer, inline SEC links, coverage banners and a right evidence drawer. Retries reuse the original question in its thread.
5. **Auth, DB History Persistence & Signed PDFs (Pending — Step 6)**:
   - `app/database/repository.py` and `app/storage.py` (`signed_citation_pdf`) are built and tested; wiring Supabase JWT auth, `/threads` persistence, and `#page=N` PDF links in `/chat` and `frontend/` remains for Step 6.
