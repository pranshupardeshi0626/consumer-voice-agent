# Consumer Voice Control Tower

[![CI](https://github.com/pranshupardeshi0626/consumer-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/pranshupardeshi0626/consumer-voice-agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

**An AI system that spots rising product complaints in customer reviews, investigates them with cited evidence, and drafts an action for a human to approve.**

Quality teams can't read thousands of reviews a month, so early signs of a bad batch, such as mold, broken seals, or missing items, get missed. This project finds them. Code handles the counting, statistics, and approvals, while AI handles the reading and writing.

![An investigation with its recommendation, recall check, and human decision form](docs/images/investigation.png)

## Key Results

| Result | Details |
| :--- | :--- |
| **14.3M → 149,692** | Raw Amazon reviews streamed, filtered, and stored for 30 products |
| **81.4% accuracy** | Complaint classification on 199 hand-labeled reviews, compared with 62.8% for a keyword baseline |
| **99.3% verified quotes** | 2,427 of 2,444 AI-extracted quotes match the original review word for word |
| **Under $0.01** | AI cost of each recent investigation, with a daily spending cap |
| **202 automated tests** | Run in CI with real PostgreSQL, a dependency audit, and a full Docker startup |

## How It Works

```mermaid
flowchart LR
    A["Reviews<br/>dataset, CSV, webhook"] --> B["AI tagging<br/>quotes checked by code"]
    B --> C["Spike detection<br/>statistics, no AI"]
    C --> D["1 AI agent<br/>investigates, drafts next step"]
    D --> E["Human decision"]
    E -->|approved only| F["Ticket"]
```

One agent investigates and drafts the recommendation in a single AI call. If the draft fails a code check, the same agent must fix it, or its action is withheld. Possible harm, such as illness, mold, or a broken seal, always gets at least high urgency from code, whatever the AI says. The agent (built with LangGraph) works from similar reviews found by vector search, customer photos, and FDA recall records. Code blocks citations to records that were not in the evidence and recall claims for products that do not match.

| Alerts ranked by importance | Photo evidence beside a verified quote |
| :---: | :---: |
| ![Alert queue with signal strength](docs/images/alerts.png) | ![Cited reviews with photo descriptions](docs/images/photo-evidence.png) |

## Engineering Highlights

* **Caught a flaw in my own results.** Incomplete baseline data was inflating alerts, and only 10 of 28 spikes held up. I added data-coverage rules and a Fisher exact test that flags spikes likely to be chance.
* **AI cannot act alone.** A PostgreSQL trigger rejects any ticket without the latest human approval, and each service has its own limited database login.
* **Built for untrusted input.** Review text is isolated from instructions, with tests for prompt injection. Photo downloads are limited to approved hosts.
* **Reliable background work.** Investigations run in a PostgreSQL job queue that retries after rate limits and recovers from crashed workers.

## Tech Stack

**Backend:** Python, FastAPI, SQLAlchemy, Pydantic, Alembic<br>
**AI:** Gemini (text, vision, embeddings), LangGraph, RAG, MCP<br>
**Data:** PostgreSQL, pgvector<br>
**Interface:** Streamlit, Plotly<br>
**DevOps:** Docker Compose, GitHub Actions, pytest, Ruff, uv

## Quick Start

Requires Docker Desktop, Python 3.11+, [uv](https://docs.astral.sh/uv/), and a Gemini API key. Commands are for Windows PowerShell.

```powershell
git clone https://github.com/pranshupardeshi0626/consumer-voice-agent.git
cd consumer-voice-agent
uv sync --locked --extra dev
Copy-Item .env.example .env                      # add your API key, passwords, and secrets
.venv\Scripts\python.exe scripts/setup_env.py    # adds limited database passwords
docker compose up -d --build --wait
.venv\Scripts\python.exe scripts/seed_users.py   # creates the two sign-in accounts
```

Open `http://localhost:8502`, sign in, and import a CSV of reviews. To load the Amazon dataset instead, follow the [setup guide](docs/setup.md).

## Limitations

* The Amazon data ends in September 2023, so the results are a historical replay, not live monitoring.
* Accuracy comes from a small sample labeled by one person, and some complaint types score much lower than others.
* Safety alerts are deliberately sensitive, so expect false alarms.

## Documentation

* [Architecture and security](docs/architecture.md): full diagram, design decisions, and approval controls
* [Results and limitations](docs/results.md): methods, accuracy per complaint type, and known weak spots
* [Setup and usage](docs/setup.md): dataset, imports, webhooks, Slack, HTTPS, and backups
