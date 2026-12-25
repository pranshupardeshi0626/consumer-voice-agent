# Consumer Voice Control Tower

An end-to-end, Python-only AI engineering portfolio project that detects rising complaints about grocery products, verifies supporting evidence (with exact quotes and strict openFDA recall matching), drafts action recommendations through a guarded multi-agent workflow, and **blocks ticket creation in code and at the database level until a human approves it**.

> **Historical replay notice:** This project uses **Amazon Reviews 2023 (Grocery & Gourmet Food)**, whose reviews span `2000-08-09` through `2023-09-12` (our 30-product cohort spans `2006-03-17` through `2023-09-07`). Everything in this repository is **historical replay, not live monitoring**.

---

## Architecture

```mermaid
flowchart LR
    RAW["Amazon 2023 .jsonl.gz"] --> ING["Phase 1: Streaming Ingestion"]
    FDA["openFDA Food Enforcement API"] --> RAG["Phase 5: RAG (pgvector + strict matcher)"]
    ING --> PG["PostgreSQL 16 + pgvector (:5433)"]
    PG --> TAG["Phase 2: LLM Tagging + Cache"]
    TAG --> DET["Phase 4: Pure-Code Detection"]
    DET --> REP["Phase 9: APScheduler Replay + Weekly Briefs"]
    DET --> RAG
    RAG --> LG["Phase 6: LangGraph (Investigator/Checker/Writer)"]
    LG --> PG
    PG --> MCP["Phase 7: MCP Server (4 tools, gated create_ticket)"]
    PG --> API["Phase 8: FastAPI + SQLAlchemy + Auth/RBAC"]
    MCP --> API
    API --> UI["Phase 8: Streamlit + Plotly Control Tower"]
    USER["Human (viewer / approver)"] --> UI
    USER --> EVAL["Phase 3: 200-Row Hand-Labeled Eval CSV"]
```

**Strict architectural boundaries (enforced by automated tests):**
* **Streamlit never queries PostgreSQL directly** — it calls FastAPI over HTTP (`test_streamlit_ui_never_imports_database_layer` checks AST imports across `src/cva/ui/`).
* **Unified LLM & Embedding interface** — `gemini` (`gemini-3.5-flash-lite` + `gemini-embedding-001`) and `openai` (`gpt-4o-mini` + `text-embedding-3-small`) sit behind `LLMProvider` and `EmbeddingProvider` protocols configured via `.env`.
* **No synthetic or mock records** in the database, UI, or demos.

---

## Stack
* **Data & Storage:** Python `3.13`, PostgreSQL `16` + `pgvector` (Docker Compose, host port `5433`), SQLAlchemy `2.x`, `psycopg 3`
* **AI & Orchestration:** `google-genai`, `openai`, Pydantic `2.x`, LangGraph, official MCP Python SDK (`mcp 2.x` `MCPServer`), APScheduler `3.x`
* **API & UI:** FastAPI, Uvicorn, Streamlit, Plotly (Python-only app logic; one minimal CSS file, zero custom JS)
* **Quality & CI:** `pytest`, `ruff`, GitHub Actions ([ci.yml](.github/workflows/ci.yml))

---

## Local Setup

### 1. Prerequisites
* Python `3.11+` and `uv` (or `pip`)
* Docker Desktop running locally
* Amazon Reviews 2023 `Grocery_and_Gourmet_Food.jsonl.gz` and `meta_Grocery_and_Gourmet_Food.jsonl.gz` placed in `data/raw/` (or point `RAW_DATA_DIR` in `.env` to them). **Never commit raw data, `user_id` values, or API keys.**

### 2. Environment & Dependencies
```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
Copy-Item .env.example .env
# Edit .env: add GEMINI_API_KEY (or OPENAI_API_KEY), random USER_HASH_SALT, JWT_SECRET,
# VIEWER_PASSWORD, and APPROVER_PASSWORD.
```

### 3. Run the Full Stack with Docker Compose
```powershell
docker compose up -d --build --wait
```
This starts all three containers sharing the existing `cva_pgdata` volume (non-root `appuser` in `cva-app:local`):
* **PostgreSQL + pgvector:** `localhost:5433` *(host port `5433` avoids conflicting with a local Windows PostgreSQL service on `5432`)*
* **FastAPI Control Tower API:** `http://localhost:8000/health` and `http://localhost:8000/docs`
* **Streamlit + Plotly UI:** `http://localhost:8502` *(host port `${UI_PORT:-8502}`; receives **zero** DB credentials — only `API_BASE_URL=http://api:8000`)*

*(Optional scheduled replay container: `docker compose --profile replay up replay`.)*

### 4. Run Pipeline Phases
```powershell
# Phase 1: Full two-pass streaming ingestion (~16 min for 14.3M reviews)
.venv\Scripts\python.exe scripts/run_ingestion.py

# Phase 2: Estimate cost first, then tag reviews in batches (default 20/call)
.venv\Scripts\python.exe scripts/run_tagging.py --min-date 2022-01-01 --max-rating 3 --estimate-only
.venv\Scripts\python.exe scripts/run_tagging.py --min-date 2022-01-01 --max-rating 3 --limit 20 --batch-size 20

# Phase 3: Create blank 200-review CSV for human labeling (then score after labeling)
.venv\Scripts\python.exe scripts/create_eval_sample.py --min-date 2022-01-01 --max-rating 3 --sample-size 200 --seed 42
.venv\Scripts\python.exe scripts/score_eval.py --csv data/eval/labeling_sample.csv

# Phase 4: Pure-code monthly metrics & spike detection (zero LLM)
.venv\Scripts\python.exe scripts/run_detection.py

# Phase 5: Embed tagged reviews into pgvector + sync openFDA food enforcement API
.venv\Scripts\python.exe scripts/run_rag_sync.py --embed-tagged --embed-limit 20 --sync-fda --fda-products 10 --no-fda-key

# Phase 6: Run LangGraph investigation (Investigator -> Checker -> Writer)
.venv\Scripts\python.exe scripts/run_investigation.py --asin B00347UJQQ --complaint-type expired_stale --query "expired stale packaging unsealed"

# Phase 9: Run APScheduler historical replay (idempotent)
.venv\Scripts\python.exe scripts/run_replay.py --start-month 2023-07-01 --end-month 2023-09-01 --scheduled --interval-seconds 1
```

### 5. Seed Users & Launch Control Tower (Phase 8)
```powershell
.venv\Scripts\python.exe scripts/seed_users.py

# Terminal 1 — FastAPI backend
.venv\Scripts\uvicorn.exe cva.api.app:app --reload --port 8000

# Terminal 2 — Streamlit UI (calls FastAPI only)
.venv\Scripts\streamlit.exe run src\cva\ui\app.py
```

### 6. Run Tests & Lint
```powershell
.venv\Scripts\ruff.exe check src tests scripts
.venv\Scripts\pytest.exe -v
```

---

## Real Measured Results (Verified Live)

### Database State (`cva-postgres`, port `5433`)
| Table | Verified Rows | Notes |
| :--- | ---: | :--- |
| `products` | `30` | `26/30` (86.7%) have valid UPCs; `171–205` active months each |
| `reviews` | `149,692` | Selected from `14,318,520` streamed rows; `933` duplicates dropped; `84` skipped; `2006-03-17` → `2023-09-07` |
| `review_tags` | `1,407` | Live `gemini-3.5-flash-lite` run (`2023-01 → 2023-09`, 1–3★); **`1,395/1,407` (99.15%) quotes verified verbatim**, `12` rejected |
| `llm_cache` | `71` | `161,911` input / `101,933` output tokens (paid-rate equiv. **~$0.30**; free tier `$0`); re-run confirmed `cache_hits=1, api_calls=0` |
| `monthly_metrics` | `498` | Pure-code calendar-month trailing 3-month baseline |
| `alerts` | `49` | `3` critical, `30` high, `16` warning (default rules: `min_count=5`, `rise>=50%`, `share_delta>=5pp`) — includes cold-start `2023-01` caveat (see Limitations) |
| `review_embeddings` | `20` | `gemini-embedding-001` (`768` dims, pgvector HNSW cosine index) |
| `fda_recalls` / `product_recall_links` | `18` / `18` | `0` false-positive matches, `18` `contextual_only` |
| `investigations` | `1` | `B00347UJQQ` (Slim Jim): 3 steps, 0 retries, `pass`, 4 verified review citations, 0 false recall claims |
| `approvals` / `tickets` | `0` / `0` | Gated by Python code + DB `CHECK` + `UNIQUE(approval_id)` |
| `users` | `2` | `viewer` (read-only) and `approver` (`scrypt` + JWT) |
| `weekly_briefs` | `44` | Real Jan–Sep 2023 replay weeks (reruns confirmed `alerts_dedup=49` and `briefs_dedup=15` with `0` duplicates) |
| `job_runs` | `15` | 6 earlier Jul–Sep runs + 9 full Jan–Sep 2023 replay runs (`completed`) |
| `ingestion_runs` | `1` | `completed` in `966.1s` (~16.1 min) across `603,274` metadata + `14,318,520` review rows |

### Real Bugs Caught & Fixed During Live Testing
1. **Gemini `response_schema` rejected `additionalProperties: false`:** Switched to `response_json_schema` while keeping strict local `extra="forbid"` Pydantic validation.
2. **Gemini model deprecation (`404` on `gemini-2.5-flash`):** Verified available models via `client.models.list()` and switched default to `gemini-3.5-flash-lite`.
3. **Token estimation accuracy:** First live 20-review batch used `2,186` in / `1,403` out vs. `2,093` / `1,300` estimated (`4.4%` / `7.9%` delta). Resumed 1,287-review batch used `148,647` in / `93,217` out vs. `142,121` / `83,655` estimated (`4.6%` / `11.4%` delta).
4. **Transient socket reset (`WinError 10054`) during bulk tagging:** Added connection/reset error matching to `_is_transient_error()` and a `60s` HTTP timeout in both Gemini and OpenAI adapters; resumed seamlessly from Postgres with zero wasted calls.
5. **openFDA false-positive Class I recall caught:** *Nutiva Coconut Oil* (`B093F2YGVF`) initially matched two *Nutiva Protein Shake* Class I recalls because both shared boilerplate tokens (`['gmo', 'non', 'usda', 'vegan']`). Added certification/dietary boilerplate to `_STOP_WORDS`, added a regression test, and flipped both to `contextual_only` (`applies_to_product=false`).
6. **openFDA API key error redaction:** Switched `urllib` (403) to `requests` (200 on anonymous public tier) and ensured full URLs containing `api_key` are never printed in exceptions.
7. **Automated test suite:** `66 passed` (`ruff check` clean) covering ingestion, tagging validation, cost estimation, prompt-injection defenses, eval metrics, pure-code detection, recall matching, LangGraph guards/retry caps, MCP approval gate, FastAPI Auth/RBAC, UI API-only AST invariant, and replay retry/logging.

---

## Security & Safety Design
* **Privacy:** Raw `user_id` (and `metadata.videos[].user_id`) are **never** stored or committed. Deduplication uses a salted SHA-256 fingerprint computed in memory.
* **Untrusted data:** Reviews and openFDA records are wrapped in `<untrusted_review>` / `<untrusted_fda_record>` delimiters with closing-tag escaping and tested against prompt-injection attempts kept strictly **outside** the dataset ([test_prompt_injection.py](tests/test_prompt_injection.py), [test_agents.py](tests/test_agents.py)).
* **3-layer human approval gate:**
  1. MCP server exposes only `search_reviews`, `get_trend`, `compare_products`, and `create_ticket` — zero approval-creation tools exist.
  2. `create_ticket_gated()` rejects missing, rejected, `needs_evidence`, non-`'human_ui'`, or non-human `decided_by` records.
  3. PostgreSQL enforces `CHECK (decision_source = 'human_ui')` and `tickets.approval_id NOT NULL UNIQUE REFERENCES approvals(approval_id)`.
* **RBAC:** FastAPI enforces `401` (unauthenticated) and `403` (`viewer` attempting decisions or ticket creation) server-side; UI button disabling is only UX convenience.

---

## Honest Limitations
1. **Historical cutoff & 2023 tail drop-off (September 2023):** Cannot detect current/live food safety issues. In our 30-product cohort, raw review volume falls sharply after March 2023 (`1,355` in Mar → `609` in Apr → `142` in Aug → `5` in partial Sep 2023), which naturally reduces `min_count>=5` alerts in later months.
2. **Cold-start baseline on `2023-01` alerts:** Because LLM tagging currently starts at `2023-01-01` (`1,407` 1–3★ reviews), the first tagged month has `baseline_avg_count = 0.00` (creating `new`-onset alerts). Tagging the prior quarter (`2022-10 → 2022-12`) fixes cold-start alerts; `2023-02` and `2023-03` already show real multi-month spikes (e.g., `B09RB75CNL` Twinings `wrong_missing_item`: `21/128` vs. baseline `3.00`, `+600%`).
3. **Human eval still blank (`0/200`):** Precision and recall per complaint type are intentionally unreported until `data/eval/labeling_sample.csv` is hand-labeled. Sampling from `rating <= 3` increases rare-class coverage but introduces rating-selection bias (documented alongside the rubric in [data/eval/README.md](data/eval/README.md)).
4. **Metadata quirks:** One product title (`Crystal Light`) is URL-encoded in Amazon's raw metadata, and legal-name variants (`Haribo` vs `Haribo of America, Inc.`) were treated as distinct `brand_key` strings during selection.
5. **openFDA API key:** The key present in local `.env` returned HTTP `403`; live openFDA verification used the anonymous public tier (`1,000 req/day`).
6. **UI verification:** FastAPI endpoints, structured logs, RBAC, and Streamlit module import were verified programmatically; interactive browser screenshots have not been captured yet.
