"""Tests for Phase 8 Auth/RBAC, server-side permission checks, and UI API-only invariant."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from cva.api.app import create_app
from cva.auth import create_access_token, hash_password, verify_password
from cva.mcp_server.tools import ApprovalRequiredError
from cva.sa_db import get_db_session

_TEST_SECRET = "9f8e7d6c5b4a3210fedcba9876543210abcdef0123456789"


@pytest.fixture(autouse=True)
def _settings():
    with patch("cva.auth.get_settings") as auth, patch("cva.api.app.get_settings") as api:
        auth.return_value.jwt_secret = api.return_value.jwt_secret = _TEST_SECRET
        yield


def _client(role: str | None = None, *, token_version: int = 0, **user_fields) -> TestClient:
    """Client signed in as a user whose current database row has this role."""
    db = MagicMock()
    row = {"user_id": 1, "email": "u@example.com", "display_name": "U", "role": role,
           "is_active": True, "token_version": 0} | user_fields
    db.get.return_value = SimpleNamespace(**row) if role else None
    app = create_app()
    app.dependency_overrides[get_db_session] = lambda: db
    client = TestClient(app)
    if role:
        token = create_access_token(1, token_version=token_version, secret=_TEST_SECRET)
        client.headers["Authorization"] = f"Bearer {token}"
    return client


def test_scrypt_password_hash_and_verify() -> None:
    h1 = hash_password("correct-horse-battery")
    h2 = hash_password("correct-horse-battery")
    assert h1 != h2  # unique random salt per user
    assert verify_password("correct-horse-battery", h1) is True
    assert verify_password("wrong-password", h1) is False


def test_streamlit_ui_never_imports_database_layer() -> None:
    """Architecture invariant: Streamlit calls FastAPI only, never Postgres directly."""
    forbidden = {"psycopg", "sqlalchemy", "cva.db", "cva.sa_db", "cva.models"}
    ui_dir = Path("src/cva/ui")
    py_files = list(ui_dir.rglob("*.py"))
    assert py_files, "Expected UI python files"

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden, f"{path} illegally imports {alias.name}"
                    assert not any(alias.name.startswith(f"{f}.") for f in forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in forbidden, f"{path} illegally imports {node.module}"
                assert not any(node.module.startswith(f"{f}.") for f in forbidden)


def test_unauthenticated_requests_return_401() -> None:
    client = _client()
    assert client.get("/health").status_code == 200
    assert client.get("/api/overview").status_code == 401
    assert client.get("/api/products").status_code == 401
    assert client.post("/api/investigations/1/decisions", json={"decision": "approved"}).status_code == 401
    assert (
        client.post(
            "/api/tickets",
            json={"approval_id": 1, "title": "T", "body": "B", "priority": "low"},
        ).status_code
        == 401
    )


def test_viewer_gets_403_on_every_mutating_endpoint() -> None:
    client = _client("viewer")
    assert client.get("/api/auth/me").status_code == 200
    for path, body in (
        ("/api/investigations/1/decisions", {"decision": "approved"}),
        ("/api/tickets", {"approval_id": 1}),
        ("/api/alerts/1/investigate", None),
    ):
        assert client.post(path, json=body).status_code == 403, path


def test_access_changes_apply_to_tokens_already_issued() -> None:
    assert _client("approver").get("/api/auth/me").json()["role"] == "approver"
    # Same token, but the account has since been disabled or its password changed
    assert _client("approver", is_active=False).get("/api/auth/me").status_code == 401
    stale = _client("approver")
    stale.app.dependency_overrides[get_db_session]().get.return_value.token_version = 1
    assert stale.get("/api/auth/me").status_code == 401


def test_health_reports_database_outage() -> None:
    client = _client()
    db = client.app.dependency_overrides[get_db_session]()
    db.execute.side_effect = OperationalError("SELECT 1", {}, Exception("down"))
    assert client.get("/health").status_code == 503
    assert client.get("/health/live").status_code == 200


def test_approver_still_blocked_if_approval_record_missing() -> None:
    with (
        patch("cva.api.app.get_pooled_conn"),
        patch(
            "cva.api.app.create_ticket_gated",
            side_effect=ApprovalRequiredError("approval_id=99 does not exist"),
        ),
    ):
        resp = _client("approver").post("/api/tickets", json={"approval_id": 99})
    assert resp.status_code == 403
    assert "does not exist" in resp.json()["detail"]


def test_streamlit_ui_has_no_custom_html_css_or_js() -> None:
    """Strict stack invariant: native Streamlit only (no custom HTML, CSS, or JS)."""
    ui_dir = Path("src/cva/ui")
    forbidden_ext = {".css", ".js", ".html", ".htm"}
    for path in ui_dir.rglob("*"):
        if path.is_file():
            assert path.suffix.lower() not in forbidden_ext, f"Forbidden UI asset: {path}"
    for py_path in ui_dir.rglob("*.py"):
        text = py_path.read_text(encoding="utf-8")
        assert "unsafe_allow_html" not in text, f"{py_path} must not use unsafe_allow_html"


def test_validate_jwt_secret_rejects_placeholders_and_short_secrets() -> None:
    from cva.auth import validate_jwt_secret

    for bad in ("", "too-short", "change-me-to-a-random-hex-string", "my-super-secret-value-1234567890"):
        with pytest.raises(RuntimeError):
            validate_jwt_secret(bad)
    validate_jwt_secret(_TEST_SECRET)


@pytest.mark.parametrize("created", [True, False])
def test_investigate_queues_a_job_without_calling_ai(created: bool) -> None:
    job = {"job_id": 7, "status": "queued"}
    with (
        patch("cva.api.app.get_pooled_conn"),
        patch("cva.api.app.enqueue_investigation", return_value=(job, created)),
    ):
        resp = _client("approver").post("/api/alerts/66/investigate")
    assert resp.status_code == 202
    assert resp.json()["job_id"] == 7
    assert resp.json()["already_active"] is not created


def test_page_size_is_capped() -> None:
    assert _client("viewer").get("/api/alerts?limit=501").status_code == 422


def test_ui_explains_timeouts() -> None:
    import httpx

    from cva.ui.api_client import APIError, ControlTowerClient

    with patch("cva.ui.api_client.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.request.side_effect = httpx.ReadTimeout("t")
        with pytest.raises(APIError, match="still working"):
            ControlTowerClient("http://x").get_overview()


def test_metering_prices_unknown_models_at_the_highest_rate() -> None:
    from cva.providers.base import TokenUsage
    from cva.providers.metering import estimate_cost_usd

    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    known = estimate_cost_usd("gemini-3.5-flash-lite", usage)
    assert known == pytest.approx(2.80)
    assert estimate_cost_usd("brand-new-model", usage) >= known
