# Setup and Usage

## Docker Compose (Recommended)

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

# Phase 6: Run LangGraph investigation (one AI agent -> code checks -> safety rules)
.venv\Scripts\python.exe scripts/run_investigation.py --asin B00347UJQQ --complaint-type expired_stale --query "expired stale packaging unsealed"

# Phase 9: Run idempotent APScheduler historical replay
.venv\Scripts\python.exe scripts/run_replay.py --start-month 2023-01-01 --end-month 2023-09-01 --scheduled --interval-seconds 1

# Back up the database and prove the backup restores (saved to backups/, which Git ignores)
.venv\Scripts\python.exe scripts/backup_db.py

# Find photo links for tagged complaint reviews in the raw file (~2 min, no AI cost)
.venv\Scripts\python.exe scripts/backfill_photos.py

# Run queued investigations outside Docker (Docker already runs this as the worker service)
.venv\Scripts\python.exe scripts/run_worker.py

# Tests & lint (set TEST_DATABASE_URL to include the real-PostgreSQL tests; each run uses its own temporary database)
.venv\Scripts\ruff.exe check src tests scripts migrations
.venv\Scripts\pytest.exe -v
```

### Importing Your Own Reviews
Approvers can upload a CSV on the **Import Reviews** page. Checking the file is free and saves nothing. After import, the worker tags `1–3★` reviews, checks recalls, and raises alerts by itself.

* **Required columns:** `product_id`, `product_title`, `review_date` (`YYYY-MM-DD`), `rating` (`1–5`), `review_text`
* **Optional columns:** `brand`, `upc`, `review_title`, `external_id`, `verified_purchase`, `photo_urls` (up to `3` `https://` links, separated by spaces)
* **Limits:** `10,000` rows and `10 MB` per import. Importing the same review again adds nothing.
* **Languages:** reviews are tagged in their original language, and quotes are checked against the original text.
* **Photos:** photos are only downloaded from hosts listed in `PHOTO_ALLOWED_HOSTS`. Add your image host in `.env` to have them checked.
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
