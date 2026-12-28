# Consumer Voice Control Tower

[![CI](https://github.com/pranshupardeshi0626/consumer-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/pranshupardeshi0626/consumer-voice-agent/actions/workflows/ci.yml)

An AI system that finds rising product complaints in grocery reviews, checks the evidence, and drafts what to do about them. **No ticket can be created until a human approves it, and the database itself enforces that.**

Built on 14.3 million real Amazon reviews with Python, FastAPI, PostgreSQL + pgvector, LangGraph, and Gemini.

![An investigation with its recommendation, recall check, and human decision form](docs/images/investigation.png)

## Highlights

* **Large-scale ingestion:** streams `14.3M` raw reviews, picks `30` products, and stores `149,692` cleaned, deduplicated reviews without keeping user IDs.
* **AI output is checked by code:** a complaint counts as verified only if its quote appears word for word in the review. `99.3%` of `2,444` tagged complaints passed.
* **Measured against human labels:** `81.4%` accuracy at picking the complaint type on `199` hand-labeled reviews, compared with `62.8%` for a keyword baseline.
* **Detection without AI:** plain code finds spikes and an exact statistical test flags those that may be chance. It marked `9` of `14` spike alerts as weak.
* **Guarded 3-agent investigations:** Investigator, Checker, and Writer agents turn complaint spikes into action drafts. They must cite real reviews and FDA records. Code removes invented citations and recall claims.
* **Corrected its own results:** incomplete baseline data was inflating alerts, and only `10` of `28` early spikes held up. Data-coverage rules now prevent this.
* **Photo evidence:** a vision model inspects customer photos without seeing the review text, so agreement between the two means something.
* **Human approval enforced at four levels,** from the API to a PostgreSQL trigger, with separate limited database logins for each service.
* **Tested against prompt injection:** review text is marked as untrusted data, and the AI agents have no way to approve anything.
* **Low, capped cost:** recent investigations cost `$0.003–$0.006` each at paid rates, and all AI calls stop at a daily budget.
* **Tested like production code:** `174` automated tests, including real PostgreSQL, plus dependency audits and a full Docker startup in CI.

> **Historical data:** the Amazon reviews end in September 2023, so the built-in results are a replay, not live monitoring. You can import your own reviews by CSV or signed webhook.

## The Problem

Quality teams at grocery brands get thousands of reviews a month. Early signs of a bad batch, such as mold, broken seals, or missing items, are easy to miss. Handing the job to an AI model alone brings new risks: invented quotes, false recall claims, and actions nobody approved.

This project uses code for anything that must be exact (counts, statistics, citations, approvals) and AI only for reading and writing. People make the decisions.

## Screenshots

| Alerts, most important first | Photo evidence beside the verified quote |
| :---: | :---: |
| ![Alert queue with signal strength](docs/images/alerts.png) | ![Cited reviews with photo descriptions](docs/images/photo-evidence.png) |

![Overview page](docs/images/overview.png)

## Tech Stack

| Area | Tools |
| :--- | :--- |
| Backend | Python, FastAPI, SQLAlchemy, Pydantic, Alembic, a PostgreSQL-backed job queue |
| Data and search | PostgreSQL 16, pgvector (HNSW) |
| AI | Gemini (text, vision, embeddings), LangGraph, MCP server, OpenAI as a configurable alternative |
| Interface | Streamlit, Plotly |
| Integrations | openFDA recalls, signed webhooks, Slack |
| Delivery | Docker Compose, Caddy, GitHub Actions, pytest, Ruff, uv, pip-audit |

## How It Works

1. **Ingest** the Amazon dataset, a CSV upload, or a signed webhook.
2. **Tag** `1–3★` reviews with a complaint type, severity, and exact quote, then verify the quote in code.
3. **Detect** spikes against the previous `3` months. Any month with a safety report also raises an alert.
4. **Investigate** an alert in a background worker, using similar reviews, customer photos, and FDA recalls.
5. **Decide:** a person approves, rejects, or asks for more evidence. Only an approval can create a ticket.

```mermaid
flowchart LR
    RAW["Amazon 2023 .jsonl.gz"] --> ING["Streaming Ingestion (2-pass)"]
    FDA["openFDA Food Enforcement API"] --> RAG["RAG: pgvector + Strict Recall Matcher"]
    ING --> PG["PostgreSQL 16 + pgvector (:5433)"]
    PG --> TAG["LLM Tagging + Cache + Quote Check"]
    TAG --> DET["Pure-Code Spike Detection + Fisher Exact Test"]
    DET --> REP["APScheduler Replay + Weekly Briefs"]
    DET --> RAG
    PHO["Customer photos"] --> LG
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
    USER --> EVAL["200-Row Human Eval CSV"]
```

**Architectural invariants enforced by automated tests:**
* **API-only UI:** Streamlit never imports `psycopg`, `sqlalchemy`, or DB modules (`test_streamlit_ui_never_imports_database_layer`), and the `cva-ui` Docker container receives **zero** DB credentials (`API_BASE_URL` only).
* **No custom HTML, CSS, or JavaScript** in the UI (`test_streamlit_ui_has_no_custom_html_css_or_js`).
* **Single configured provider/model** (`gemini-3.5-flash-lite` + `gemini-embedding-001` by default, behind `LLMProvider` / `EmbeddingProvider` protocols; manual `.env` switch to `openai` available, no silent fallback).
* **No synthetic or mock records** in the database, UI, or demos.

## Engineering Decisions

* **Found and corrected my own inflated results.** An early version reported `28` complaint spikes. The baseline months were only `7–9%` tagged, so normal months looked like spikes. After tagging the missing reviews, `10` held up. The rules now refuse to compare months that are under `95%` tagged.
* **Small numbers get a proper test.** A `+80%` rise from `8` to `15` complaints sounds alarming, but one alert like that would happen `37%` of the time by chance. Reports on weak spikes say so, and that line is added by code so the AI cannot leave it out.
* **Recalls must match strictly.** Loose name matching linked coconut oil to a protein shake recall. A recall now applies only on a barcode or strict product match. Everything else is shown as context.
* **Slow AI work left the web requests.** Investigations run in a queue that survives crashes, retries after rate limits, and discards late results from dead workers.

## Results

| Measure | Result |
| :--- | :--- |
| Reviews processed / stored | `14,318,520` / `149,692` |
| Tagged reviews | `2,509`, of which `2,444` are complaints |
| Complaints with a word-for-word verified quote | `2,427` of `2,444` (`99.3%`) |
| Complaint-type accuracy on `199` hand-labeled reviews | `81.4%`, compared with `62.8%` for a keyword baseline (macro F1 `0.713` and `0.478`) |
| Alerts under current rules | `14` spikes (`2` strong, `3` moderate, `9` weak) and `68` safety reports |
| Products checked against openFDA | `30` of `30`, with `1` product-line match |
| Photos showing a problem that match the written complaint | `39` of `55` (agreement, not accuracy) |

See [measured results and limitations](docs/results.md) for the full tables, methods, and known weak spots. The main limits are a small test set labeled by one person, weak results on some complaint types, noisy safety alerts, and historical data.

## Quick Start

Needs Docker Desktop, Python `3.11+`, [uv](https://docs.astral.sh/uv/), and a Gemini API key.

```powershell
uv sync --locked --extra dev
Copy-Item .env.example .env                      # then set the API key, passwords, and secrets
.venv\Scripts\python.exe scripts/setup_env.py    # adds the limited database passwords
docker compose up -d --build --wait
.venv\Scripts\python.exe scripts/seed_users.py
```

Open `http://localhost:8502`. The database starts empty: load the Amazon dataset or import a CSV. See [setup and usage](docs/setup.md) for the data download, pipeline commands, webhooks, Slack, HTTPS, and backups.

## Security and Safety
* **Privacy:** Raw `user_id` (and `metadata.videos[].user_id`) are never stored or committed; deduplication hashes in memory using a salted SHA-256 `dedup_key`.
* **Untrusted data:** Reviews and openFDA records are wrapped in `<untrusted_review>` / `<untrusted_fda_record>` delimiters with closing-tag escaping; adversarial tests live strictly outside the dataset ([tests/test_prompt_injection.py](tests/test_prompt_injection.py)).
* **4-layer human approval gate:** (1) MCP server exposes zero approval-creation tools; (2) `create_ticket_gated()` accepts only an approval ID, verifies it is the latest `approved` human decision, and copies the ticket text from the approved recommendation; (3) a PostgreSQL trigger independently rejects any ticket whose approval is not the latest `approved` decision for that investigation; (4) a unique index allows one ticket per investigation.
* **Limited database logins:** the API, worker, and MCP server each use their own role. Only the API can record approvals. The worker and MCP server cannot, even if compromised, and none can edit an approval or recommendation afterwards. The admin login is used only for migrations, account seeding, and backups.
* **Auth & RBAC:** `scrypt` password hashes and server-side `401`/`403` checks. Role and account status are read from the database on every request, so disabling, demoting, or changing the password of an account takes effect immediately. Failed logins are limited per account (`5` in 5 minutes) and per address (`50`), and the limits survive restarts.
* **Cost control:** every AI call is logged with its estimated paid-rate cost, and calls stop at `LLM_DAILY_BUDGET_USD` per UTC day (default `$1.00`). See the Quality page.
* **Photo downloads:** only `https` links on an allowlist of hosts are opened, with no redirects, a `5 MB` limit, and a file-type check, so a review cannot make the server call internal addresses.
