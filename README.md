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
    API -->|queues jobs| PG
    PG --> WRK["Investigation Worker"]
    WRK --> LG
    SHOP["CSV upload / signed webhook"] --> API
    WRK -->|tags and checks imports| PG
    WRK --> SLK["Slack"]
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
uv sync --locked --extra dev
Copy-Item .env.example .env
# Edit .env: set GEMINI_API_KEY (or OPENAI_API_KEY), random USER_HASH_SALT,
# strong random JWT_SECRET (>= 32 chars, no placeholder words),
# VIEWER_PASSWORD, APPROVER_PASSWORD, and POSTGRES_PASSWORD (first start only).
.venv\Scripts\python.exe scripts/setup_env.py   # adds the limited database passwords
```

### 3. Start Full Stack (`postgres`, `migrate`, `api`, `worker`, `ui`)
```powershell
docker compose up -d --build --wait
.venv\Scripts\python.exe scripts/seed_users.py
```
* **Streamlit Control Tower UI:** `http://localhost:8502` *(override with `UI_PORT`)*
* **FastAPI Docs:** `http://localhost:8000/docs`
* **PostgreSQL + pgvector:** `localhost:5433` *(override with `POSTGRES_PORT`; avoids conflicts with local Postgres on `5432`)*

All ports are open to this computer only. For public access, point a domain at the server, set `DOMAIN` in `.env`, and run `docker compose --profile https up -d --build --wait`. Caddy then serves the UI over HTTPS with automatic certificates.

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

# Back up the database and prove the backup restores (saved to backups/, which Git ignores)
.venv\Scripts\python.exe scripts/backup_db.py

# Run queued investigations outside Docker (Docker already runs this as the worker service)
.venv\Scripts\python.exe scripts/run_worker.py

# Tests & lint (set TEST_DATABASE_URL to include the real-PostgreSQL tests; each run uses its own temporary database)
.venv\Scripts\ruff.exe check src tests scripts migrations
.venv\Scripts\pytest.exe -v
```

### Importing Your Own Reviews
Approvers can upload a CSV on the **Import Reviews** page. Checking the file is free and saves nothing. After import, the worker tags `1–3★` reviews, checks recalls, and raises alerts by itself.

* **Required columns:** `product_id`, `product_title`, `review_date` (`YYYY-MM-DD`), `rating` (`1–5`), `review_text`
* **Optional columns:** `brand`, `upc`, `review_title`, `external_id`, `verified_purchase`
* **Limits:** `10,000` rows and `10 MB` per import. Importing the same review again adds nothing.
* **Privacy:** emails and phone numbers in the text are removed before saving. Unknown columns are ignored. Names inside the text are not removed.

Other systems can send reviews to `POST /api/webhooks/reviews`. Set `WEBHOOK_SECRET` (at least 32 characters) in `.env`, then sign each request:

```python
import hashlib, hmac, json, time
import httpx

body = json.dumps({"source": "my_shop", "reviews": [{
    "product_id": "SKU-1", "product_title": "Green Tea", "review_date": "2026-12-01",
    "rating": 1, "review_text": "Arrived stale", "external_id": "review-981",
}]}).encode()
timestamp = str(int(time.time()))  # Requests older than 5 minutes are refused
signature = hmac.new(WEBHOOK_SECRET.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
httpx.post(url, content=body, headers={
    "X-CVA-Timestamp": timestamp, "X-CVA-Signature": "sha256=" + signature.hexdigest(),
})
```

### Slack Messages and Alert Feedback
* **Slack:** set `SLACK_WEBHOOK_URL` in `.env` to send new alerts and approved tickets to a channel. An alert that becomes critical is sent again, even if someone already closed it. Failed messages are retried up to `5` times. Only alerts for this month or last month are sent. Set `APP_URL` to add a link to the app.
* **Feedback:** on each alert, approvers can record whether it was real, a false alarm, or unsure. The Quality page shows the result per complaint type. Feedback does not change the detection rules by itself.

### Screenshots
*No screenshots are committed yet — capture them locally after signing in at `http://localhost:8502` (Overview, Products, Alert Investigation, Tickets & History, Weekly Brief, Import Reviews, Quality).*

---

## Real Measured Results (Verified Live)

| Table / Metric | Verified Value | Details |
| :--- | ---: | :--- |
| `products` | `30` | `26/30` (86.7%) have valid UPCs; `171–205` active months each |
| `reviews` | `149,692` | Streamed from `14,318,520` raw rows (`933` duplicates dropped, `84` skipped, `2006-03-17` → `2023-09-07`) |
| `review_tags` | `2,509` | All `1–3★` reviews from `2022-10 → 2023-09`, plus the 2022 eval sample, via `gemini-3.5-flash-lite` (`v1.0`); **`2,492/2,509` (99.3%) passed the quote check**, `17` rejected |
| `llm_cache` | `128` | `285,880` input / `180,895` output tokens across cached tagging batches (paid-rate equivalent `~$0.54`) |
| `review_embeddings` | `1,688 / 2,509` | `gemini-embedding-001` (`768` dims, pgvector HNSW). Covers every tagged 2023 review; the `821` reviews tagged later for the Oct–Dec 2022 baseline are not embedded |
| `fda_recalls` / `product_recall_links` | `69` / `75` | All `30` products checked against live openFDA, reading every result page: **`1` product-line match** (`B08F641QFR` Pamela's Baking & Pancake Mix) and **`74` `contextual_only`** |
| `monthly_metrics` / `alerts` | `928` / `82` | Rules `r1.1`: **`14` spike alerts** on fully tagged baselines and **`68` safety reports** for human review (`4` critical, `75` high, `3` warning). The `49` superseded `r1.0` alerts are kept for comparison (see below) |
| `investigations` | `3` | The latest (alert `#178`) ran under `r1.1`: all `8` cited reviews are from the alert month, March 2023, with verified quotes, for `$0.0025`. The first two were run under the older rules, before evidence was limited to the alert month. For alert `#66` (Twinings, March), only `2` of `8` cited reviews were from March |
| `weekly_briefs` / `job_runs` | `44` / `33` | Jan–Sep 2023 replay (`b1.1`; `44` older `b1.0` briefs kept). Rerunning the replay added `0` alerts and `0` briefs |
| Tagging accuracy (`n=199`, **provisional**) | **`81.4%`** (Macro F1 **`0.713`**) | Human labels are still being checked, so this may change. Beats `keyword_regex_baseline` (`62.8%`, Macro F1 `0.478`); `98.5%` quotes verified, `42.4%` exact severity match (see breakdown below) |
| Automated tests & lint | `147 passed` / clean | Includes `53` tests against real PostgreSQL: review imports, Slack delivery, alert feedback, approval gate, database roles, job queue, budget cap, login limits, baseline coverage, and evidence dates |

### Correction: Earlier Spike Alerts Were Overstated
Earlier versions of this README reported `28` "real 3-month baseline spikes". That was wrong. Only `7–9%` of Oct–Dec 2022 reviews had been tagged, against `100%` from January 2023, so baselines were too low and ordinary months looked like spikes.

After tagging the missing `821` reviews, **`10` of those `28` alerts still hold**. For example, the Twinings March 2023 alert is a `+200%` rise, not `+600%`. Rules `r1.1` now refuse to raise a spike unless at least `95%` of `1–3★` reviews are tagged in the alert month and every baseline month.

### Tagging Evaluation (Provisional, `n=199`)

> **Provisional:** the project owner is still checking the human labels, so every score in this section may change.

Scored against `199/200` labeled reviews (`1` blank row skipped, `0` invalid, no prompt or baseline tuning before scoring) using `gemini-3.5-flash-lite` (`prompt_version=v1.0`):

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 |
| :--- | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite` | **`0.814`** | **`0.773`** | **`0.742`** | **`0.713`** |
| `keyword_regex_baseline` | `0.628` | `0.527` | `0.514` | `0.478` |

* **Quote verified rate (eval set):** `0.985` | **Severity exact match (`198` labeled):** `0.424`

| `complaint_type` | Support | Predicted | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `safety_illness` | `6` | `10` | `0.400` | `0.667` | `0.500` |
| `expired_stale` | `15` | `17` | `0.824` | `0.933` | `0.875` |
| `packaging_damage` | `33` | `32` | `0.875` | `0.849` | `0.862` |
| `quality_taste` | `96` | `97` | `0.897` | `0.906` | `0.901` |
| `wrong_missing_item` | `18` | `31` | `0.581` | `1.000` | `0.735` |
| `other_complaint` | `21` | `6` | `0.833` | `0.238` | `0.370` |
| `no_complaint` | `10` | `6` | `1.000` | `0.600` | `0.750` |

### Real Bugs Caught & Fixed During Live Testing
1. **Gemini `response_schema` rejected `additionalProperties: false`:** Switched to `response_json_schema` while preserving strict local Pydantic `extra="forbid"` validation.
2. **Model deprecation (`404` on `gemini-2.5-flash`):** Switched default to live-verified `gemini-3.5-flash-lite`.
3. **Socket reset (`WinError 10054`) during bulk tagging:** Added connection/reset retries and a `60s` HTTP timeout in Gemini/OpenAI adapters.
4. **Two false-positive openFDA Class I recalls caught and fixed:** *Nutiva Coconut Oil* vs. *Protein Shake* (shared `gmo`, `non`, `usda`, `vegan`) and *Navitas Goji Berries* vs. *Goji Bar* (shared `dried`, `goji` from ingredient text). Both now have regression tests in [tests/test_rag.py](tests/test_rag.py).
5. **Slow AI calls moved out of web requests:** one investigation took `14.95s` against a `15s` UI timeout. `POST /api/alerts/{id}/investigate` now queues a job and returns `202`; a worker runs it, retries after rate limits, and recovers jobs from crashed workers.
6. **Approval concurrency hardening:** `submit_decision` locks investigation/alert rows (`FOR UPDATE`), and `create_ticket_gated()` takes the same lock and rejects superseded approvals and unknown `cited_sources`.

---

## Security & Safety
* **Privacy:** Raw `user_id` (and `metadata.videos[].user_id`) are never stored or committed; deduplication hashes in memory using a salted SHA-256 `dedup_key`.
* **Untrusted data:** Reviews and openFDA records are wrapped in `<untrusted_review>` / `<untrusted_fda_record>` delimiters with closing-tag escaping; adversarial tests live strictly outside the dataset ([tests/test_prompt_injection.py](tests/test_prompt_injection.py)).
* **4-layer human approval gate:** (1) MCP server exposes zero approval-creation tools; (2) `create_ticket_gated()` accepts only an approval ID, verifies it is the latest `approved` human decision, and copies the ticket text from the approved recommendation; (3) a PostgreSQL trigger independently rejects any ticket whose approval is not the latest `approved` decision for that investigation; (4) a unique index allows one ticket per investigation.
* **Limited database logins:** the API, worker, and MCP server each use their own role. Only the API can record approvals. The worker and MCP server cannot, even if compromised, and none can edit an approval or recommendation afterwards. The admin login is used only for migrations, account seeding, and backups.
* **Auth & RBAC:** `scrypt` password hashes and server-side `401`/`403` checks. Role and account status are read from the database on every request, so disabling, demoting, or changing the password of an account takes effect immediately. Failed logins are limited per account (`5` in 5 minutes) and per address (`50`), and the limits survive restarts.
* **Cost control:** every AI call is logged with its estimated paid-rate cost, and calls stop at `LLM_DAILY_BUDGET_USD` per UTC day (default `$1.00`). See the Quality page.

---

## Honest Limitations
1. **Historical cutoff (September 2023):** Data ends `2023-09-07`, and review volume drops >50% after March 2023 (`1,355` in Mar → `609` in Apr → `142` in Aug → `5` in Sep). Not live monitoring.
2. **Provisional eval, small sample & known class weaknesses (`n=199`):** The labels are still being checked. `safety_illness` has only `6` labeled examples (`F1=0.500`, wide uncertainty), `other_complaint` has low recall (`0.238`) because mixed/size/price complaints spill into `quality_taste` or `wrong_missing_item`, `wrong_missing_item` over-predicts (`P=0.581`), and exact severity agreement is `42.4%` (subjective boundary between `low`/`medium`/`high`/`critical`). `1` of `200` rows remained blank.
3. **Safety alerts are deliberately noisy:** every tagged `safety_illness` report raises an alert, but the tagger's provisional precision on that class is only `0.40` (`n=6` labeled). Treat them as a review queue, not confirmed incidents.
4. **`4–5★` reviews untagged:** Zero `4–5★` reviews are tagged, which can miss defects buried inside mixed high-rating reviews.
5. **Metadata quirks:** `Crystal Light` title is URL-encoded in Amazon's raw metadata; legal brand variants (`Haribo` vs `Haribo of America, Inc.`) were treated separately during selection; `355` rows share exact `(parent_asin, date, lower(text))`.
6. **No SSO or MFA:** accounts are email and password only. Everyone using the web UI shares its address, so the per-address login limit applies to them together.
7. **Imported reviews need history before spikes appear:** a spike needs reviews in each of the `3` previous months. Safety reports alert from the first review.
8. **Some imported reviews may stay untagged:** a review the AI refuses or answers badly is given up on after at most `3` tries. The Import Reviews page shows how many are untagged.
