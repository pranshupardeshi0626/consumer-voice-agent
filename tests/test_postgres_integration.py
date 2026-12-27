"""Tests against real PostgreSQL, covering guarantees that mocks cannot prove.

Set TEST_DATABASE_URL to a server where databases can be created. Each run creates its own
cva_test_<random> database and drops only that one.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from fastapi import HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from cva.agents import jobs
from cva.auth import authenticate, hash_password
from cva.config import Settings
from cva.detection.engine import DetectionConfig, run_detection
from cva.mcp_server.tools import ApprovalRequiredError, create_ticket_gated
from cva.providers.base import RateLimitError, TokenUsage
from cva.providers.metering import BudgetExceededError, MeteredLLM, UsageMeter
from cva.rag.retriever import search_similar_reviews

ADMIN_URL = os.getenv("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="TEST_DATABASE_URL is not set")
MODEL = "test-model"
REC = {
    "headline": "Inspect seal line",
    "recommended_action": "Check the March batch.",
    "urgency": "high",
    "cited_sources": [],
}


@pytest.fixture(scope="module")
def db_url() -> Iterator[str]:
    name = f"cva_test_{uuid.uuid4().hex}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            url = urlsplit(ADMIN_URL)._replace(path=f"/{name}").geturl()
            root = Path(__file__).parents[1]
            with psycopg.connect(url) as conn:  # Upgrade a database that predates migrations
                conn.execute((root / "sql" / "init.sql").read_text(encoding="utf-8"))
            config = Config()
            config.set_main_option("script_location", str(root / "migrations"))
            config.attributes["url"] = url.replace("postgresql://", "postgresql+psycopg://", 1)
            command.upgrade(config, "head")
            command.upgrade(config, "head")  # Running again changes nothing
            yield url
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def conn(db_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(db_url, row_factory=dict_row) as c:
        yield c


@pytest.fixture
def asin(conn: psycopg.Connection) -> str:
    value = uuid.uuid4().hex[:10]
    conn.execute("INSERT INTO products (parent_asin, title) VALUES (%s, 'Tea')", (value,))
    conn.commit()
    return value


def _investigation(conn: psycopg.Connection, asin: str) -> int:
    row = conn.execute(
        "INSERT INTO investigations (parent_asin, complaint_type, status, findings_json,"
        " checker_json, recommendation_json)"
        " VALUES (%s, 'expired_stale', 'supported', '{}', '{}', %s) RETURNING investigation_id",
        (asin, Jsonb(REC)),
    ).fetchone()
    conn.commit()
    return row["investigation_id"]


def _decide(conn: psycopg.Connection, inv: int, decision: str, *, commit: bool = True) -> int:
    conn.execute(
        "SELECT 1 FROM investigations WHERE investigation_id = %s FOR UPDATE", (inv,)
    )
    row = conn.execute(
        "INSERT INTO approvals (investigation_id, decision, decided_by)"
        " VALUES (%s, %s, 'qa@example.com') RETURNING approval_id",
        (inv, decision),
    ).fetchone()
    if commit:
        conn.commit()
    return row["approval_id"]


def _raw_ticket(conn: psycopg.Connection, approval: int, inv: int, asin: str) -> None:
    conn.execute(
        "INSERT INTO tickets (approval_id, investigation_id, parent_asin, title, body, priority)"
        " VALUES (%s, %s, %s, 'T', 'B', 'low')",
        (approval, inv, asin),
    )


@pytest.mark.parametrize("decision", ["rejected", "needs_evidence"])
def test_database_itself_blocks_unapproved_tickets(conn, asin, decision) -> None:
    inv = _investigation(conn, asin)
    approval = _decide(conn, inv, decision)
    with pytest.raises(psycopg.errors.CheckViolation, match="ticket blocked"):
        _raw_ticket(conn, approval, inv, asin)


def test_database_itself_blocks_superseded_and_mismatched_approvals(conn, asin) -> None:
    inv, other = _investigation(conn, asin), _investigation(conn, asin)
    approved = _decide(conn, inv, "approved")
    with pytest.raises(psycopg.errors.CheckViolation):
        _raw_ticket(conn, approved, other, asin)
    conn.rollback()
    _decide(conn, inv, "rejected")
    with pytest.raises(psycopg.errors.CheckViolation):
        _raw_ticket(conn, approved, inv, asin)


def test_approving_twice_creates_one_ticket_with_the_approved_text(conn, asin) -> None:
    inv = _investigation(conn, asin)
    first = create_ticket_gated(conn, approval_id=_decide(conn, inv, "approved"))
    second = create_ticket_gated(conn, approval_id=_decide(conn, inv, "approved"))
    assert (first["already_existed"], second["already_existed"]) == (False, True)
    rows = conn.execute(
        "SELECT title, body, priority FROM tickets WHERE investigation_id = %s", (inv,)
    ).fetchall()
    assert rows == [
        {"title": REC["headline"], "body": REC["recommended_action"], "priority": "high"}
    ]


def test_rejection_in_progress_beats_ticket_creation(conn, db_url, asin) -> None:
    inv = _investigation(conn, asin)
    approved = _decide(conn, inv, "approved")
    _decide(conn, inv, "rejected", commit=False)  # Holds the investigation lock

    def create() -> None:
        with psycopg.connect(db_url, row_factory=dict_row) as other:
            create_ticket_gated(other, approval_id=approved)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(create)
        with pytest.raises(TimeoutError):
            future.result(timeout=1)  # Waits for the decision instead of racing it
        conn.commit()
        with pytest.raises(ApprovalRequiredError, match="superseded"):
            future.result(timeout=10)


def _review(conn, asin: str, month: date, tag: str | None = None, vec: bool = False) -> int:
    rid = conn.execute(
        "INSERT INTO reviews (dedup_key, parent_asin, asin, rating, title, text, review_ts_ms,"
        " review_at, review_month) VALUES (%s, %s, %s, 1, 't', 'x', 1, %s, %s)"
        " RETURNING review_id",
        (uuid.uuid4().hex, asin, asin, month, month),
    ).fetchone()["review_id"]
    if tag:
        conn.execute(
            "INSERT INTO review_tags (review_id, prompt_version, provider, model, complaint_type,"
            " severity) VALUES (%s, 'v1.0', 'test', %s, %s, 'low')",
            (rid, MODEL, tag),
        )
    if vec:
        conn.execute(
            "INSERT INTO review_embeddings (review_id, provider, model, dimensions, embedding)"
            " VALUES (%s, 'test', 'emb', 768, %s::vector)",
            (rid, str([1.0] * 768)),
        )
    return rid


def test_untagged_baseline_suppresses_spike_until_tagged(conn, asin) -> None:
    for _ in range(4):
        _review(conn, asin, date(2022, 12, 1))
    for _ in range(6):
        _review(conn, asin, date(2023, 1, 1), "expired_stale")

    def detect() -> list:
        _, alerts = run_detection(conn, config=DetectionConfig(), model=MODEL)
        return [a for a in alerts if a.parent_asin == asin]

    assert detect() == []
    conn.execute(
        "INSERT INTO review_tags (review_id, prompt_version, provider, model, complaint_type,"
        " severity) SELECT review_id, 'v1.0', 'test', %s, 'no_complaint', 'none' FROM reviews"
        " WHERE parent_asin = %s ON CONFLICT DO NOTHING",
        (MODEL, asin),
    )
    assert len(detect()) == 1


def test_evidence_search_stays_inside_the_month(conn, asin) -> None:
    wanted = _review(conn, asin, date(2023, 3, 1), vec=True)
    for month in (date(2023, 2, 1), date(2023, 4, 1)):
        _review(conn, asin, month, vec=True)
    provider = SimpleNamespace(model="emb", embed_texts=lambda texts: [[1.0] * 768])
    hits = search_similar_reviews(
        conn,
        query="q",
        embedding_provider=provider,
        parent_asin=asin,
        since_month=date(2023, 3, 1),
        as_of_month=date(2023, 3, 1),
    )
    assert [h.review_id for h in hits] == [wanted]


# --- Limited database roles


def _denied(conn: psycopg.Connection, role: str, sql: str) -> bool:
    try:
        with conn.transaction():
            conn.execute(f"SET LOCAL ROLE {role}")
            conn.execute(sql)
    except psycopg.errors.InsufficientPrivilege:
        return True
    return False


@pytest.mark.parametrize(
    ("role", "sql"),
    [
        ("cva_mcp", "INSERT INTO approvals (investigation_id, decision, decided_by) VALUES (1, 'approved', 'x')"),
        ("cva_worker", "INSERT INTO approvals (investigation_id, decision, decided_by) VALUES (1, 'approved', 'x')"),
        ("cva_worker", "INSERT INTO tickets (title) VALUES ('x')"),
        ("cva_mcp", "SELECT * FROM users"),
        ("cva_worker", "SELECT * FROM users"),
        ("cva_api", "UPDATE approvals SET decision = 'approved'"),
        ("cva_api", "UPDATE investigations SET recommendation_json = '{}'"),
        ("cva_mcp", "UPDATE investigations SET recommendation_json = '{}'"),
        ("cva_api", "UPDATE users SET role = 'approver'"),
        ("cva_api", "UPDATE alerts SET complaint_count = 0"),
        ("cva_api", "ALTER TABLE tickets DISABLE TRIGGER ALL"),
        ("cva_mcp", "CREATE TABLE sneaky (id INT)"),
    ],
)
def test_limited_roles_cannot_bypass_the_gate(conn, role, sql) -> None:
    assert _denied(conn, role, sql)


@pytest.mark.parametrize("role", ["cva_api", "cva_mcp"])
def test_limited_roles_can_file_an_approved_ticket(conn, asin, role) -> None:
    inv = _investigation(conn, asin)
    approval = _decide(conn, inv, "approved")
    conn.execute(f"SET ROLE {role}")
    assert create_ticket_gated(conn, approval_id=approval)["already_existed"] is False
    conn.execute("RESET ROLE")


# --- Job queue


@pytest.fixture
def settings(db_url: str) -> Settings:
    u = urlsplit(db_url)
    return Settings(
        _env_file=None,
        postgres_host=u.hostname,
        postgres_port=u.port,
        postgres_user=u.username,
        postgres_password=u.password,
        postgres_db=u.path[1:],
        llm_model=MODEL,
        llm_daily_budget_usd=1000,
    )


@pytest.fixture
def alert(conn, asin) -> Iterator[int]:
    alert_id = conn.execute(
        "INSERT INTO alerts (parent_asin, complaint_type, period_month, rule_version,"
        " alert_severity, complaint_count, total_reviews, complaint_share, baseline_avg_count,"
        " baseline_avg_share, share_delta, thresholds_json) VALUES"
        " (%s, 'expired_stale', '2023-03-01', 't', 'high', 6, 10, 0.6, 1, 0.1, 0.5, '{}')"
        " RETURNING alert_id",
        (asin,),
    ).fetchone()["alert_id"]
    conn.commit()
    yield alert_id
    conn.rollback()
    conn.execute("DELETE FROM investigation_jobs")
    conn.commit()


class _FakeLLM:
    name, model = "test", MODEL

    def __init__(self, error: Exception | None = None) -> None:
        self.error, self.calls = error, 0

    def generate_structured(self, *, response_schema, **_) -> tuple[str, TokenUsage]:
        self.calls += 1
        if self.error:
            raise self.error
        fields = {
            "InvestigatorOutput": {"summary": "s", "recall_assessment": "none",
                                   "claims_recall_applies": False, "evidence_sufficient": False},
            "CheckerOutput": {"verdict": "insufficient_evidence"},
            "WriterOutput": {"outcome": "insufficient_evidence", "headline": "h",
                             "recommended_action": "a", "owner_team": "QA", "urgency": "low",
                             "rationale": "r"},
        }[response_schema.__name__]
        return response_schema(**fields).model_dump_json(), TokenUsage(10, 5)


def _providers(llm: _FakeLLM):
    emb = SimpleNamespace(model="emb", embed_texts=lambda texts: [[1.0] * 768])
    return lambda settings, job_id: (emb, llm)


def _job(conn, job_id: int) -> dict:
    conn.rollback()
    return conn.execute(
        "SELECT * FROM investigation_jobs WHERE job_id = %s", (job_id,)
    ).fetchone()


def test_repeated_clicks_share_one_job(conn, alert) -> None:
    first, created = jobs.enqueue_investigation(conn, alert_id=alert, requested_by="a")
    again, created_again = jobs.enqueue_investigation(conn, alert_id=alert, requested_by="b")
    assert (created, created_again) == (True, False)
    assert first["job_id"] == again["job_id"]


def test_two_workers_never_take_the_same_job(conn, db_url, alert) -> None:
    jobs.enqueue_investigation(conn, alert_id=alert, requested_by="a")
    conn.commit()

    def claim(name: str):
        with psycopg.connect(db_url, row_factory=dict_row) as c:
            return jobs.claim_job(c, name)

    with ThreadPoolExecutor(8) as pool:
        got = [j for j in pool.map(claim, "abcdefgh") if j]
    assert len(got) == 1


def test_job_saves_its_investigation_and_links_the_alert(conn, settings, alert) -> None:
    job, _ = jobs.enqueue_investigation(conn, alert_id=alert, requested_by="a")
    conn.commit()
    assert jobs.run_job(settings, jobs.claim_job(conn, "w"), _providers(_FakeLLM())) == "completed"
    done = _job(conn, job["job_id"])
    row = conn.execute(
        "SELECT alert_id FROM investigations WHERE investigation_id = %s",
        (done["investigation_id"],),
    ).fetchone()
    assert row == {"alert_id": alert}


def test_rate_limit_retries_once_then_fails_with_a_safe_message(conn, settings, alert) -> None:
    job, _ = jobs.enqueue_investigation(conn, alert_id=alert, requested_by="a")
    conn.commit()
    providers = _providers(_FakeLLM(RateLimitError("secret provider detail")))
    assert jobs.run_job(settings, jobs.claim_job(conn, "w"), providers) == "queued"
    assert jobs.claim_job(conn, "w") is None  # Waits before retrying
    conn.execute("UPDATE investigation_jobs SET run_after = NOW()")
    conn.commit()
    assert jobs.run_job(settings, jobs.claim_job(conn, "w"), providers) == "failed"
    assert "secret" not in _job(conn, job["job_id"])["error_message"]


def test_dead_worker_is_replaced_and_its_late_result_discarded(conn, settings, alert) -> None:
    jobs.enqueue_investigation(conn, alert_id=alert, requested_by="a")
    conn.commit()
    dead = jobs.claim_job(conn, "dead")
    conn.execute("UPDATE investigation_jobs SET lease_expires_at = NOW() - INTERVAL '1 second'")
    conn.commit()
    live = jobs.claim_job(conn, "live")
    assert live["job_id"] == dead["job_id"]
    assert jobs.run_job(settings, dead, _providers(_FakeLLM())) == "lost"
    assert jobs.run_job(settings, live, _providers(_FakeLLM())) == "completed"
    saved = conn.execute(
        "SELECT count(*) AS n FROM investigations WHERE alert_id = %s", (alert,)
    ).fetchone()
    assert saved["n"] == 1


# --- Cost limits and login protection


def test_budget_stops_calls_before_they_are_made(conn, settings) -> None:
    llm = _FakeLLM()
    capped = settings.model_copy(update={"llm_daily_budget_usd": 0.00001})
    metered = MeteredLLM(llm, UsageMeter(capped, "budget_test"))
    call = {"system_prompt": "s", "user_prompt": "u"}
    from cva.agents.schemas import CheckerOutput

    conn.execute("DELETE FROM llm_usage_logs")
    conn.commit()
    metered.generate_structured(response_schema=CheckerOutput, **call)
    with pytest.raises(BudgetExceededError):
        metered.generate_structured(response_schema=CheckerOutput, **call)
    assert llm.calls == 1
    row = conn.execute("SELECT task_name, input_tokens, output_tokens FROM llm_usage_logs").fetchone()
    assert row == {"task_name": "budget_test", "input_tokens": 10, "output_tokens": 5}


def test_login_limits_cover_one_account_and_many(conn, db_url) -> None:
    conn.execute(
        "INSERT INTO users (email, display_name, password_hash, role)"
        " VALUES ('qa@example.com', 'QA', %s, 'approver')",
        (hash_password("right-password"),),
    )
    conn.commit()
    engine = create_engine(db_url.replace("postgresql://", "postgresql+psycopg://", 1))

    def attempt(email: str, password: str, ip: str) -> int:
        with Session(engine) as db:
            db.connection().exec_driver_sql("SET ROLE cva_api")
            try:
                authenticate(db, email=email, password=password, ip=ip)
            except HTTPException as exc:
                return exc.status_code
            finally:
                db.rollback()
                db.connection().exec_driver_sql("RESET ROLE")
                db.commit()
            return 200

    assert attempt("QA@example.com", "right-password", "1.1.1.1") == 200
    # Changing address does not reset the limit on one account
    codes = [attempt("qa@example.com", "wrong", f"2.2.2.{i}") for i in range(6)]
    assert codes == [401] * 5 + [429]
    assert attempt("qa@example.com", "right-password", "3.3.3.3") == 429
    # Trying many accounts from one address is limited too
    conn.execute(
        "INSERT INTO login_failures (email, ip) SELECT 'user' || n, '9.9.9.9'"
        " FROM generate_series(1, 50) n"
    )
    conn.commit()
    assert attempt("someone@example.com", "wrong", "9.9.9.9") == 429
    engine.dispose()
