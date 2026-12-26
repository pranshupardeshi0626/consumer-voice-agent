# Consumer Voice Control Tower

A Python-only AI engineering project that detects rising complaints about grocery products from real Amazon reviews, verifies supporting evidence (verbatim quotes and strict openFDA recall matching), drafts action recommendations through a guarded multi-agent workflow, and **blocks ticket creation in code and at the database level until a human approves it**.

> **Historical replay notice:** This project uses **Amazon Reviews 2023 (Grocery & Gourmet Food)**, whose reviews span `2000-08-09` through `2023-09-12` (our 30-product cohort spans `2006-03-17` through `2023-09-07`). Everything here is **historical replay, not live monitoring**.

---

## Problem
Grocery brand and QA managers face thousands of noisy reviews every month. Early defect spikes — stale stock, damaged seals, missing counts, or illness reports — are easy to miss until refunds or negative ratings pile up. On the other hand, naive LLM automation risks hallucinated quotes, false-positive FDA recall claims, and unapproved tickets.

This system separates **deterministic math** (counts, shares, baselines, approval gates) from **bounded LLM reasoning** (tagging, investigation, drafting), keeping humans strictly in charge of decisions.

---

## Architecture

```mermaid
flowchart LR
    RAW["Amazon 2023 .jsonl.gz"] --> ING["Streaming Ingestion (2-pass)"]
    FDA["openFDA Food Enforcement API"] --> RAG["RAG: pgvector + Strict Recall Matcher"]
    ING --> PG["PostgreSQL 16 + pgvector (:5433)"]
    PG --> TAG["LLM Tagging + Cache + Quote Check"]
    TAG --> DET["Pure-Code Spike Detection"]
    DET --> REP["APScheduler Replay + Weekly Briefs"]
    DET --> RAG
    RAG --> LG["LangGraph: Investigator / Checker / Writer"]
    LG --> PG
    PG --> MCP["MCP Server (4 tools, gated create_ticket)"]
    PG --> API["FastAPI + SQLAlchemy + Auth/RBAC"]
    MCP --> API
    API --> UI["Native Streamlit + Plotly UI (API-only)"]
    USER["Human (viewer / approver)"] --> UI
    USER --> EVAL["200-Row Hand-Labeled Eval CSV"]
```

**Architectural invariants enforced by automated tests:**
* **API-only UI:** Streamlit never imports `psycopg`, `sqlalchemy`, or DB modules (`test_streamlit_ui_never_imports_database_layer`), and the `cva-ui` Docker container receives **zero** DB credentials (`API_BASE_URL` only).
* **No custom HTML, CSS, or JavaScript** in the UI (`test_streamlit_ui_has_no_custom_html_css_or_js`).
* **Single configured provider/model** (`gemini-3.5-flash-lite` + `gemini-embedding-001` by default, behind `LLMProvider` / `EmbeddingProvider` protocols; manual `.env` switch to `openai` available, no silent fallback).
* **No synthetic or mock records** in the database, UI, or demos.

---

## Setup (Docker Compose — Recommended)

### 1. Prerequisites
* Docker Desktop running locally
* Python `3.11+` and `uv` (for running CLI scripts & tests)
* Amazon Reviews 2023 `Grocery_and_Gourmet_Food.jsonl.gz` and `meta_Grocery_and_Gourmet_Food.jsonl.gz` placed in `data/raw/` (or point `RAW_DATA_DIR` in `.env` to them). **Never commit raw data, `user_id` values, or API keys.**

### 2. Configure Environment
```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
Copy-Item .env.example .env
# Edit .env: set GEMINI_API_KEY (or OPENAI_API_KEY), random USER_HASH_SALT,
# strong random JWT_SECRET (>= 32 chars, no placeholder words),
# VIEWER_PASSWORD, and APPROVER_PASSWORD.
```

### 3. Start Full Stack (`postgres`, `api`, `ui`)
```powershell
docker compose up -d --build --wait
.venv\Scripts\python.exe scripts/seed_users.py
```
* **Streamlit Control Tower UI:** `http://localhost:8502` *(override with `UI_PORT`)*
* **FastAPI Docs:** `http://localhost:8000/docs`
* **PostgreSQL + pgvector:** `localhost:5433` *(override with `POSTGRES_PORT`; avoids conflicts with local Postgres on `5432`)*

*(Optional replay container: `docker compose --profile replay up replay`.)*

### 4. Pipeline Commands (Local `.venv`)
```powershell
# Phase 1: Two-pass streaming ingestion (~16 min across 14.3M reviews)
.venv\Scripts\python.exe scripts/run_ingestion.py

# Phase 2: Cost estimate first, then batched LLM tagging
.venv\Scripts\python.exe scripts/run_tagging.py --min-date 2023-01-01 --max-rating 3 --estimate-only
.venv\Scripts\python.exe scripts/run_tagging.py --min-date 2023-01-01 --max-rating 3 --batch-size 20 --yes

# Phase 3: Create blank 200-row sample, label by hand, then compare LLM vs keyword baseline
.venv\Scripts\python.exe scripts/create_eval_sample.py --min-date 2022-01-01 --max-rating 3 --sample-size 200 --seed 42
.venv\Scripts\python.exe scripts/label_cli.py
.venv\Scripts\python.exe scripts/score_eval.py --csv data/eval/labeling_sample.csv

# Phase 4: Pure-code monthly metrics & spike alerts (zero LLM)
.venv\Scripts\python.exe scripts/run_detection.py

# Phase 5: Embed tagged reviews into pgvector + sync all 30 products on openFDA
.venv\Scripts\python.exe scripts/run_rag_sync.py --embed-tagged --embed-limit 1500 --batch-size 50 --sync-fda --fda-products 30 --no-fda-key

# Phase 6: Run LangGraph investigation (Investigator -> Checker -> Writer)
.venv\Scripts\python.exe scripts/run_investigation.py --asin B00347UJQQ --complaint-type expired_stale --query "expired stale packaging unsealed"

# Phase 9: Run idempotent APScheduler historical replay
.venv\Scripts\python.exe scripts/run_replay.py --start-month 2023-01-01 --end-month 2023-09-01 --scheduled --interval-seconds 1

# Tests & lint
.venv\Scripts\ruff.exe check src tests scripts
.venv\Scripts\pytest.exe -v
```

### Screenshots
*No screenshots are committed yet — capture them locally after signing in at `http://localhost:8502` (Overview, Products, Alert Investigation, Tickets & History, Weekly Brief, Quality).*

---

## Real Measured Results (Verified Live)

| Table / Metric | Verified Value | Details |
| :--- | ---: | :--- |
| `products` | `30` | `26/30` (86.7%) have valid UPCs; `171–205` active months each |
| `reviews` | `149,692` | Streamed from `14,318,520` raw rows (`933` duplicates dropped, `84` skipped, `2006-03-17` → `2023-09-07`) |
| `review_tags` | `1,407` | `2023-01 → 2023-09` (`1–3★`) via `gemini-3.5-flash-lite`; **`1,395/1,407` (99.15%) verbatim quotes verified**, `12` rejected |
| `llm_cache` | `71` | `161,911` input / `101,933` output tokens (paid-rate equiv. `~$0.30`; free tier `$0`); re-run hit cache with `0` API calls |
| `review_embeddings` | `970 / 1,407` (`68.9%`) | `gemini-embedding-001` (`768` dims, pgvector HNSW); remaining `437` paused cleanly on free-tier `1,000/day` quota |
| `fda_recalls` / `product_recall_links` | `44` / `50` | All `30` products checked against live openFDA: **`1` product-line match** (`B08F641QFR` Pamela's Baking & Pancake Mix) and **`49` `contextual_only`** |
| `monthly_metrics` / `alerts` | `498` / `49` | `3` critical, `30` high, `16` warning (`21` cold-start `2023-01` alerts + `28` real 3-month baseline spikes; UI filter toggles `49 → 28`) |
| `investigations` | `1` | `B00347UJQQ` (Slim Jim): 3 steps, 0 retries, `pass`, 4 verified review citations, 0 false recall claims |
| `weekly_briefs` / `job_runs` | `44` / `15` | Jan–Sep 2023 historical replay weeks; reruns produced `0` duplicate alerts and `0` duplicate briefs |
| Human evaluation CSV | `0 / 200` labeled | Precision/recall intentionally **unreported** until human labeling is complete |
| Automated tests & lint | `77 passed` / clean | Includes RBAC, approval gating, superseded-approval concurrency, prompt injection, recall regressions, and native-UI/API-only invariants |

### Real Bugs Caught & Fixed During Live Testing
1. **Gemini `response_schema` rejected `additionalProperties: false`:** Switched to `response_json_schema` while preserving strict local Pydantic `extra="forbid"` validation.
2. **Model deprecation (`404` on `gemini-2.5-flash`):** Switched default to live-verified `gemini-3.5-flash-lite`.
3. **Socket reset (`WinError 10054`) during bulk tagging:** Added connection/reset retries and a `60s` HTTP timeout in Gemini/OpenAI adapters.
4. **Two false-positive openFDA Class I recalls caught and fixed:** *Nutiva Coconut Oil* vs. *Protein Shake* (shared `gmo`, `non`, `usda`, `vegan`) and *Navitas Goji Berries* vs. *Goji Bar* (shared `dried`, `goji` from ingredient text). Both now have regression tests in [tests/test_rag.py](tests/test_rag.py).
5. **Clean `429` / `502` error mapping:** `POST /api/alerts/{id}/investigate` maps `RateLimitError` to HTTP `429` (instead of generic `500`).
6. **Approval concurrency hardening:** `submit_decision` locks investigation/alert rows (`FOR UPDATE`), and `create_ticket_gated()` rejects superseded approvals and unknown `cited_sources`.

---

## Security & Safety
* **Privacy:** Raw `user_id` (and `metadata.videos[].user_id`) are never stored or committed; deduplication hashes in memory using a salted SHA-256 `dedup_key`.
* **Untrusted data:** Reviews and openFDA records are wrapped in `<untrusted_review>` / `<untrusted_fda_record>` delimiters with closing-tag escaping; adversarial tests live strictly outside the dataset ([tests/test_prompt_injection.py](tests/test_prompt_injection.py)).
* **4-layer human approval gate:** (1) MCP server exposes zero approval-creation tools; (2) `create_ticket_gated()` verifies an existing, `approved`, `'human_ui'`, latest non-superseded record and valid `cited_sources`; (3) DB `CHECK (decision_source = 'human_ui')`; (4) `tickets.approval_id NOT NULL UNIQUE`.
* **Auth & RBAC:** `scrypt` per-user salted password hashes, `JWT_SECRET` strength/placeholder validation (`>= 32` chars), sliding-window login rate limiting (`429`), and server-side `401`/`403` enforcement (including on `POST /api/alerts/{id}/investigate`).

---

## Honest Limitations
1. **Historical cutoff (September 2023):** Data ends `2023-09-07`, and review volume drops >50% after March 2023 (`1,355` in Mar → `609` in Apr → `142` in Aug → `5` in Sep). Not live monitoring.
2. **Human evaluation pending (`0 / 200`):** No accuracy/precision/recall numbers are claimed until `data/eval/labeling_sample.csv` is labeled by hand and scored against the keyword baseline.
3. **Partial embedding coverage (`970 / 1,407` = `68.9%`):** Paused on Gemini's free-tier daily quota (`1,000` texts/day).
4. **Cold-start `2023-01` alerts:** Because tagging starts at `2023-01-01`, `21 / 49` alerts have `baseline_avg_count = 0.00`. Use the UI filter to hide them or tag `2022-10 → 2022-12`.
5. **`4–5★` reviews untagged:** Zero `4–5★` reviews are tagged, which can miss defects buried inside mixed high-rating reviews.
6. **Metadata quirks & local-only auth:** `Crystal Light` title is URL-encoded in Amazon's raw metadata; legal brand variants (`Haribo` vs `Haribo of America, Inc.`) were treated separately during selection; `355` rows share exact `(parent_asin, date, lower(text))`. Auth runs over local HTTP without MFA/SSO and uses an in-memory per-process rate limiter.
7. **No Alembic migrations or lockfile yet:** Schema uses idempotent `sql/init.sql` (`CREATE TABLE IF NOT EXISTS`), and `pyproject.toml` uses `>=` version ranges.
