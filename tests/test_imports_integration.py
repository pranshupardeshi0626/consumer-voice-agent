"""Imports, notifications, and feedback against real PostgreSQL with fake outside services."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from cva.api.app import create_app
from cva.auth import CurrentUser, get_current_user
from cva.automation import notify
from cva.config import Settings
from cva.detection.engine import shift_month
from cva.ingestion.imports import (
    ImportFormatError,
    parse_csv,
    parse_rows,
    redact_contact_details,
    store_reviews,
)
from cva.ingestion.process import MAX_TAG_ATTEMPTS, process_imports
from cva.providers.base import EmptyReplyError, ProviderError, RateLimitError, TokenUsage
from cva.sa_db import get_db_session

HEADER = "product_id,product_title,review_date,rating,review_text\n"
THIS_MONTH = datetime.now(UTC).date().replace(day=1)
SECRET = "0123456789abcdef0123456789abcdef"


# --- File checks (no database)


def test_csv_reports_bad_rows_by_spreadsheet_row_and_keeps_good_ones() -> None:
    parsed = parse_csv(
        (
            "\ufeff" + HEADER.strip() + ",Customer Name\n"
            'P1,Tea,2024-05-01,1,"Stale, ""awful""\nand old",Ann\n'
            "P1,Tea,2024-05-01,9,Bad rating,Bob\n"
            "P1,Tea,2999-01-01,2,Future,Cy\n"
            "P1,Tea,2024-05-01,2,,Dee\n"
        ).encode()
    )
    assert [r.review_text for r in parsed.rows] == ['Stale, "awful" and old']
    assert [(e["row"], e["column"]) for e in parsed.errors] == [
        (3, "rating"),
        (4, "review_date"),
        (5, "review_text"),
    ]
    assert parsed.ignored_columns == ["customer name"]


@pytest.mark.parametrize(
    "content", [b"", b"product_id,rating\nP1,1\n", "caf\xe9".encode("latin-1"), b"x" * 10_485_761]
)
def test_unusable_files_are_refused(content: bytes) -> None:
    with pytest.raises(ImportFormatError):
        parse_csv(content)


def test_contact_details_are_removed_but_codes_are_kept() -> None:
    text = "Mail a.b@shop.co.uk or (555) 123-4567 / 555-123-4567. UPC 0-12345-67890-5, lot 20240501"
    assert redact_contact_details(text) == (
        "Mail [email removed] or [phone removed] / [phone removed]. UPC 0-12345-67890-5, lot 20240501"
    )


# --- Pipeline


def _row(product: str, month, n: int, rating: int = 1, text: str = "tastes stale") -> dict:
    return {
        "product_id": product,
        "product_title": "Imported Tea",
        "review_date": month.isoformat(),
        "rating": rating,
        "review_text": f"{text} {n}",
        "external_id": f"{product}-{month}-{n}",
    }


def _import(conn: psycopg.Connection, rows: list[dict]) -> dict:
    parsed = parse_rows(rows)
    assert not parsed.errors
    conn.execute("SET ROLE cva_api")  # Proves the limited login is enough
    out = store_reviews(conn, parsed, source="shop", uploaded_by="qa@example.com")
    conn.execute("RESET ROLE")
    conn.commit()
    return out


class _Tagger:
    """Fake AI that tags every review with one complaint type."""

    name, model = "test", "test-model"

    def __init__(self, kind: str = "expired_stale", reply: str | Exception | None = None) -> None:
        self.kind, self.reply, self.calls = kind, reply, 0

    def generate_structured(self, *, user_prompt: str, **_) -> tuple[str, TokenUsage]:
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        if self.reply is not None:
            return self.reply, TokenUsage()
        ids = [int(p.split(" ")[0]) for p in user_prompt.split("review_id=")[1:]]
        tags = [
            {"review_id": i, "complaint_type": self.kind, "severity": "low", "exact_quote": "stale"}
            for i in ids
        ]
        return json.dumps({"tags": tags}), TokenUsage(10, 10)


_EMB = SimpleNamespace(
    name="test",
    model=Settings.model_fields["embedding_model"].default,
    dimensions=768,
    embed_texts=lambda t: [[1.0] * 768 for _ in t],
)


def _process(settings, tagger: _Tagger) -> None:
    for _ in range(20):
        if not process_imports(
            settings, llm_factory=lambda *_: tagger, embedding_factory=lambda *_: _EMB
        ):
            return
    raise AssertionError("Import processing never finished")


@pytest.fixture
def product(conn) -> str:
    conn.execute("UPDATE import_batches SET processed_at = NOW()")
    conn.execute("UPDATE reviews SET tag_attempts = 99")
    conn.commit()
    return "P" + uuid.uuid4().hex[:8]


def _alerts(conn, product: str) -> list[dict]:
    conn.rollback()
    return conn.execute(
        "SELECT * FROM alerts WHERE parent_asin = %s ORDER BY period_month", (product,)
    ).fetchall()


def test_reimporting_the_same_reviews_adds_nothing(conn, product) -> None:
    rows = [_row(product, THIS_MONTH, n) for n in range(3)]
    assert _import(conn, [*rows, rows[0]])["inserted"] == 3
    again = _import(conn, rows)
    assert (again["inserted"], again["duplicates"]) == (0, 3)


def test_first_month_of_a_new_product_is_not_a_spike(conn, settings, product) -> None:
    _import(conn, [_row(product, THIS_MONTH, n) for n in range(8)])
    _process(settings, _Tagger())
    assert _alerts(conn, product) == []


def test_real_spike_in_imported_reviews_raises_an_alert(conn, settings, product) -> None:
    history = [
        _row(product, shift_month(THIS_MONTH, -k), n, rating=5)
        for k in (1, 2, 3)
        for n in range(10)
    ]
    tagger = _Tagger()
    _import(conn, history + [_row(product, THIS_MONTH, n) for n in range(25)])
    _process(settings, tagger)
    alerts = _alerts(conn, product)
    assert [(a["period_month"], a["complaint_count"]) for a in alerts] == [(THIS_MONTH, 25)]
    assert tagger.calls == 2  # 25 low ratings in batches of 20. High ratings are never sent.
    embedded = conn.execute(
        "SELECT count(*) AS n FROM review_embeddings JOIN reviews USING (review_id)"
        " WHERE parent_asin = %s",
        (product,),
    ).fetchone()
    assert embedded["n"] == 25


def test_growing_safety_problem_escalates_the_same_alert(conn, settings, product) -> None:
    _import(conn, [_row(product, THIS_MONTH, 0)])
    _process(settings, _Tagger("safety_illness"))
    first = _alerts(conn, product)
    conn.execute("UPDATE alerts SET status = 'needs_evidence' WHERE parent_asin = %s", (product,))
    conn.commit()
    _import(conn, [_row(product, THIS_MONTH, n) for n in range(1, 6)])
    _process(settings, _Tagger("safety_illness"))
    second = _alerts(conn, product)
    assert [a["alert_severity"] for a in first + second] == ["high", "critical"]
    assert second[0]["alert_id"] == first[0]["alert_id"]
    assert second[0]["status"] == "needs_evidence"  # Human decisions are not overwritten


@pytest.mark.parametrize("reply", ["not json", '{"tags": []}'])
def test_untaggable_reviews_stop_costing_money(conn, settings, product, reply) -> None:
    _import(conn, [_row(product, THIS_MONTH, 0)])
    tagger = _Tagger(reply=reply)
    _process(settings, tagger)
    assert tagger.calls <= MAX_TAG_ATTEMPTS
    _process(settings, tagger)
    assert tagger.calls <= MAX_TAG_ATTEMPTS


class _Picky(_Tagger):
    """Fails on reviews containing BLOCKED and tags the rest."""

    def __init__(self, error: Exception | str) -> None:
        super().__init__("safety_illness")
        self.error = error

    def generate_structured(self, *, user_prompt: str, **kw) -> tuple[str, TokenUsage]:
        self.reply = self.error if "BLOCKED" in user_prompt else None
        return super().generate_structured(user_prompt=user_prompt, **kw)


@pytest.mark.parametrize("error", [EmptyReplyError("empty"), ProviderError("400"), "not json"])
def test_one_bad_review_does_not_block_or_spoil_the_others(conn, settings, product, error) -> None:
    _import(conn, [_row(product, THIS_MONTH, 0, text="BLOCKED")])
    _import(conn, [_row(product, THIS_MONTH, n) for n in range(1, 4)])
    tagger = _Picky(error)
    _process(settings, tagger)
    assert _alerts(conn, product)[0]["complaint_count"] == 3
    assert tagger.calls == 5  # One batch, then each review once
    waiting = conn.execute("SELECT count(*) AS n FROM import_batches WHERE processed_at IS NULL")
    assert waiting.fetchone()["n"] == 0


def test_import_without_complaints_needs_no_ai(conn, settings, product) -> None:
    _import(conn, [_row(product, THIS_MONTH, n, rating=5) for n in range(3)])
    no_ai = MagicMock(side_effect=ValueError("GEMINI_API_KEY is not set in .env"))
    assert process_imports(settings, llm_factory=no_ai, embedding_factory=no_ai) is False
    no_ai.assert_not_called()


def test_a_single_refused_review_is_given_up(conn, settings, product) -> None:
    _import(conn, [_row(product, THIS_MONTH, 0)])
    tagger = _Tagger(reply=EmptyReplyError("empty"))
    _process(settings, tagger)
    assert tagger.calls == MAX_TAG_ATTEMPTS


@pytest.mark.parametrize("count", [1, 8])
def test_outage_never_marks_reviews_as_untaggable(conn, settings, product, count) -> None:
    _import(conn, [_row(product, THIS_MONTH, n) for n in range(count)])
    down = _Tagger(reply=ProviderError("503"))
    for _ in range(MAX_TAG_ATTEMPTS + 1):
        with pytest.raises(ProviderError):
            _process(settings, down)
    _process(settings, _Tagger("safety_illness"))
    assert _alerts(conn, product)[0]["complaint_count"] == count


def test_rate_limit_leaves_the_import_waiting(conn, settings, product) -> None:
    batch = _import(conn, [_row(product, THIS_MONTH, 0)])["batch_id"]
    with pytest.raises(RateLimitError):
        _process(settings, _Tagger(reply=RateLimitError("slow down")))
    row = conn.execute(
        "SELECT processed_at, tag_attempts FROM import_batches b JOIN reviews r"
        " ON r.import_batch_id = b.batch_id WHERE batch_id = %s",
        (batch,),
    ).fetchone()
    assert row == {"processed_at": None, "tag_attempts": 0}


def test_worker_role_can_process_and_notify(conn, db_url, settings, product) -> None:
    """Runs as cva_worker, so a missing database permission fails here and not in production."""
    _import(conn, [{**_row(product, THIS_MONTH, 0), "brand": "Acme"}])
    from contextlib import contextmanager

    from cva.db import get_conn as real

    @contextmanager
    def as_worker(s):
        with real(s) as c:
            c.execute("SET SESSION AUTHORIZATION cva_worker")
            c.commit()
            yield c

    recall = {"recall_number": f"F-{product}", "recalling_firm": "Acme", "product_description": "x"}
    slack = settings.model_copy(update={"slack_webhook_url": "https://slack.test/x"})
    with (
        patch("cva.ingestion.process.get_conn", as_worker),
        patch("cva.automation.notify.get_conn", as_worker),
        patch("cva.ingestion.process.fetch_openfda_recalls", return_value=[recall]),
        patch("cva.automation.notify.requests.post", return_value=MagicMock(status_code=200)),
    ):
        _process(settings, _Tagger("safety_illness"))
        assert notify.send_notifications(slack) >= 1
    row = conn.execute(
        "SELECT recalls_checked_at IS NOT NULL AS ok FROM products WHERE parent_asin = %s",
        (product,),
    ).fetchone()
    assert row["ok"]


# --- Slack


def _slack(settings):
    return settings.model_copy(update={"slack_webhook_url": "https://slack.test/secret-path"})


@pytest.fixture
def ticket(conn, asin) -> int:
    conn.execute("DELETE FROM notifications")
    conn.execute("UPDATE alerts SET rule_version = 'other'")
    inv = conn.execute(
        "INSERT INTO investigations (parent_asin, complaint_type, status, findings_json,"
        " checker_json, recommendation_json) VALUES (%s, 'expired_stale', 'supported', '{}', '{}',"
        " '{}') RETURNING investigation_id",
        (asin,),
    ).fetchone()["investigation_id"]
    approval = conn.execute(
        "INSERT INTO approvals (investigation_id, decision, decided_by)"
        " VALUES (%s, 'approved', 'qa') RETURNING approval_id",
        (inv,),
    ).fetchone()["approval_id"]
    ticket_id = conn.execute(
        "INSERT INTO tickets (approval_id, investigation_id, parent_asin, title, body, priority)"
        " VALUES (%s, %s, %s, 'Check <!channel> seals', 'Do it', 'high') RETURNING ticket_id",
        (approval, inv, asin),
    ).fetchone()["ticket_id"]
    conn.commit()
    yield ticket_id
    conn.rollback()
    conn.execute("DELETE FROM tickets")
    conn.commit()


def test_ticket_reaches_slack_exactly_once(conn, settings, ticket) -> None:
    ok = MagicMock(status_code=200)
    with patch("cva.automation.notify.requests.post", return_value=ok) as post:
        assert notify.send_notifications(_slack(settings)) == 1
        assert notify.send_notifications(_slack(settings)) == 0
    text = post.call_args.kwargs["json"]["text"]
    assert "&lt;!channel&gt;" in text and "<!channel>" not in text


def test_failed_delivery_is_retried_without_storing_secrets(conn, settings, ticket) -> None:
    import requests

    lost = requests.Timeout("https://slack.test/secret-path")
    with patch("cva.automation.notify.requests.post", side_effect=lost):
        assert notify.send_notifications(_slack(settings)) == 0
        assert notify.send_notifications(_slack(settings)) == 0  # Waits before retrying
    row = conn.execute("SELECT status, attempts, error_message FROM notifications").fetchone()
    assert row == {"status": "pending", "attempts": 1, "error_message": "Timeout"}
    conn.execute("UPDATE notifications SET next_attempt_at = NOW()")
    conn.commit()
    ok = MagicMock(status_code=200)
    with patch("cva.automation.notify.requests.post", return_value=ok):
        assert notify.send_notifications(_slack(settings)) == 1


@pytest.mark.parametrize("status", ["open", "rejected", "ticket_created"])
def test_escalation_to_critical_always_reaches_slack(conn, settings, product, status) -> None:
    conn.execute("DELETE FROM notifications")
    conn.execute(
        "DELETE FROM alerts WHERE alert_id NOT IN (SELECT alert_id FROM investigations"
        " WHERE alert_id IS NOT NULL)"
    )
    conn.commit()
    slack = settings.model_copy(update={"slack_webhook_url": "https://slack.test/x"})
    with patch(
        "cva.automation.notify.requests.post", return_value=MagicMock(status_code=200)
    ) as req:
        _import(conn, [_row(product, THIS_MONTH, 0)])
        _process(settings, _Tagger("safety_illness"))
        notify.send_notifications(slack)
        conn.execute("UPDATE alerts SET status = %s WHERE parent_asin = %s", (status, product))
        conn.commit()
        req.reset_mock()
        _import(conn, [_row(product, THIS_MONTH, n) for n in range(1, 6)])
        _process(settings, _Tagger("safety_illness"))
        notify.send_notifications(slack)
        notify.send_notifications(slack)
    mine = [c.kwargs["json"]["text"] for c in req.call_args_list]
    assert len([t for t in mine if "Critical alert" in t]) == 1


def test_old_alerts_never_flood_slack(conn, settings, alert) -> None:
    conn.execute("DELETE FROM notifications")
    conn.execute("UPDATE alerts SET rule_version = 'other' WHERE alert_id <> %s", (alert,))
    conn.execute(
        "UPDATE alerts SET rule_version = %s WHERE alert_id = %s", (notify.RULE_VERSION, alert)
    )
    conn.commit()
    with patch("cva.automation.notify.requests.post") as req:
        notify.send_notifications(
            settings.model_copy(update={"slack_webhook_url": "https://s.t/x"})
        )
    req.assert_not_called()


# --- API


@pytest.fixture
def api(db_url, settings):
    engine = create_engine(db_url.replace("postgresql://", "postgresql+psycopg://", 1))
    user = CurrentUser(user_id=1, email="qa@example.com", display_name="QA", role="approver")

    def session():
        with Session(engine) as db:
            db.connection().exec_driver_sql("SET SESSION AUTHORIZATION cva_api")
            yield db
            db.rollback()
            db.connection().exec_driver_sql("RESET SESSION AUTHORIZATION")
            db.commit()

    app = create_app()
    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[get_current_user] = lambda: user
    config = settings.model_copy(update={"webhook_secret": SECRET})
    with (
        patch("cva.api.app.get_settings", return_value=config),
        patch.object(type(config), "as_role", lambda self, role: self),
    ):
        client = TestClient(app)
        client.user = user
        yield client
    engine.dispose()


def _signed(payload: dict, *, secret: str = SECRET, age: int = 0) -> dict:
    body = json.dumps(payload).encode()
    stamp = str(int(time.time()) - age)
    sig = hmac.new(secret.encode(), stamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    return {
        "content": body,
        "headers": {"X-CVA-Timestamp": stamp, "X-CVA-Signature": f"sha256={sig}"},
    }


def test_webhook_accepts_only_fresh_signed_requests(api, product) -> None:
    url = "/api/webhooks/reviews"
    good = {"source": "shop", "reviews": [_row(product, THIS_MONTH, 1), {"rating": 1}]}
    assert api.post(url, json=good).status_code == 401
    assert api.post(url, **_signed(good, secret="x" * 32)).status_code == 401
    assert api.post(url, **_signed(good, age=600)).status_code == 401
    tampered = _signed(good) | {"content": b"{}"}
    assert api.post(url, **tampered).status_code == 401
    resp = api.post(url, **_signed(good))
    assert resp.status_code == 202
    assert (resp.json()["inserted"], resp.json()["rejected"]) == (1, 1)
    fake_amazon = good | {"source": "amazon_2023"}
    assert api.post(url, **_signed(fake_amazon)).status_code == 422


def test_csv_dry_run_saves_nothing(api, conn, product) -> None:
    body = (HEADER + f"{product},Tea,{THIS_MONTH},1,Stale\n").encode()
    checked = api.post("/api/imports?source=shop&dry_run=true", content=body)
    assert checked.json()["valid"] == 1
    count = "SELECT count(*) AS n FROM reviews WHERE parent_asin = %s"
    assert conn.execute(count, (product,)).fetchone()["n"] == 0
    assert api.post("/api/imports?source=shop", content=body).json()["inserted"] == 1
    assert api.get("/api/imports").json()["items"][0]["untagged"] == 1


def test_viewers_cannot_import_or_give_feedback(api, alert) -> None:
    api.user.role = "viewer"
    assert api.post("/api/imports?source=shop", content=b"x").status_code == 403
    assert api.post(f"/api/alerts/{alert}/feedback", json={"verdict": "real"}).status_code == 403


def test_latest_feedback_counts(api, conn, alert) -> None:
    conn.execute(
        "UPDATE alerts SET rule_version = %s WHERE alert_id = %s", (notify.RULE_VERSION, alert)
    )
    conn.commit()
    for verdict in ("real", "false_alarm"):
        assert (
            api.post(f"/api/alerts/{alert}/feedback", json={"verdict": verdict}).status_code == 201
        )
    shown = {a["alert_id"]: a["feedback"] for a in api.get("/api/alerts?limit=500").json()["items"]}
    assert shown[alert] == "false_alarm"
    quality = api.get("/api/quality").json()["alert_feedback"]
    assert quality == [
        {"complaint_type": "expired_stale", "real": 0, "false_alarm": 1, "unsure": 0}
    ]
