# Architecture and Security

## System Diagram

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
    RAG --> LG["LangGraph: 1 AI agent + code checks + safety rules"]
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

* **One AI agent, not three.** In a 40-alert test, adding an AI Checker made no measurable difference on normal alerts, so code does the checking ([results](results.md#one-agent-or-three)). A draft that fails a check goes back to the same agent, at most twice, and then loses its action.

## Security and Safety
* **Privacy:** Raw `user_id` (and `metadata.videos[].user_id`) are never stored or committed; deduplication hashes in memory using a salted SHA-256 `dedup_key`.
* **Emergencies:** the AI can raise urgency but never lower it. Safety alerts, reviews with danger words, and reviews the AI marks as possible harm get at least high urgency and a human check ([safety.py](../src/cva/agents/safety.py)). The word check cannot recognize every wording.
* **Prompt attacks:** links are removed from AI output, and reviews with text aimed at the AI are pointed out to the reviewer. `scripts/check_agent_prompt.py` attacks the live prompt. Run it after changing the prompt or model.
* **Untrusted data:** Product names, reviews, and openFDA records are wrapped in `<untrusted_review>` / `<untrusted_fda_record>` delimiters with closing-tag escaping; adversarial tests live strictly outside the dataset ([tests/test_prompt_injection.py](../tests/test_prompt_injection.py)).
* **4-layer human approval gate:** (1) MCP server exposes zero approval-creation tools; (2) `create_ticket_gated()` accepts only an approval ID, verifies it is the latest `approved` human decision, and copies the ticket text from the approved recommendation; (3) a PostgreSQL trigger independently rejects any ticket whose approval is not the latest `approved` decision for that investigation; (4) a unique index allows one ticket per investigation.
* **Limited database logins:** the API, worker, and MCP server each use their own role. Only the API can record approvals. The worker and MCP server cannot, even if compromised, and none can edit an approval or recommendation afterwards. The admin login is used only for migrations, account seeding, and backups.
* **Auth & RBAC:** `scrypt` password hashes and server-side `401`/`403` checks. Role and account status are read from the database on every request, so disabling, demoting, or changing the password of an account takes effect immediately. Failed logins are limited per account (`5` in 5 minutes) and per address (`50`), and the limits survive restarts.
* **Cost control:** every AI call is logged with its estimated paid-rate cost, and calls stop at `LLM_DAILY_BUDGET_USD` per UTC day (default `$1.00`). See the Quality page.
* **Photo downloads:** only `https` links on an allowlist of hosts are opened, with no redirects, a `5 MB` limit, and a file-type check, so a review cannot make the server call internal addresses.
