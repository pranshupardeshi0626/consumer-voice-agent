"""Tests for Phase 8 Auth/RBAC, server-side permission checks, and UI API-only invariant."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from cva.api.app import create_app
from cva.auth import CurrentUser, create_access_token, hash_password, verify_password
from cva.mcp_server.tools import ApprovalRequiredError

_TEST_SECRET = "9f8e7d6c5b4a3210fedcba9876543210abcdef0123456789"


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
    client = TestClient(create_app())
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


def test_viewer_gets_403_on_mutating_approval_and_ticket_endpoints() -> None:
    viewer = CurrentUser(user_id=1, email="viewer@example.com", display_name="Viewer", role="viewer")
    token = create_access_token(viewer, secret=_TEST_SECRET)
    client = TestClient(create_app())

    with patch("cva.auth.get_settings") as mock_settings:
        mock_settings.return_value.jwt_secret = _TEST_SECRET
        headers = {"Authorization": f"Bearer {token}"}
        assert client.get("/api/auth/me", headers=headers).status_code == 200
        assert (
            client.post(
                "/api/investigations/1/decisions",
                headers=headers,
                json={"decision": "approved", "comment": "trying to bypass"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/tickets",
                headers=headers,
                json={"approval_id": 1, "title": "Bypass", "body": "Should fail", "priority": "high"},
            ).status_code
            == 403
        )


def test_approver_still_blocked_if_approval_record_missing() -> None:
    approver = CurrentUser(
        user_id=2, email="approver@example.com", display_name="Approver", role="approver"
    )
    token = create_access_token(approver, secret=_TEST_SECRET)
    client = TestClient(create_app())

    with (
        patch("cva.auth.get_settings") as mock_settings,
        patch("cva.api.app.get_conn"),
        patch(
            "cva.api.app.create_ticket_gated",
            side_effect=ApprovalRequiredError("approval_id=99 does not exist"),
        ),
    ):
        mock_settings.return_value.jwt_secret = _TEST_SECRET
        resp = client.post(
            "/api/tickets",
            headers={"Authorization": f"Bearer {token}"},
            json={"approval_id": 99, "title": "Inspect", "body": "Check seal", "priority": "high"},
        )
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
    import pytest

    from cva.auth import validate_jwt_secret

    for bad in ("", "too-short", "change-me-to-a-random-hex-string", "my-super-secret-value-1234567890"):
        with pytest.raises(RuntimeError):
            validate_jwt_secret(bad)
    validate_jwt_secret(_TEST_SECRET)


def test_login_rate_limiter_blocks_after_max_failures() -> None:
    import pytest
    from fastapi import HTTPException

    from cva.auth import LoginRateLimiter

    limiter = LoginRateLimiter(max_attempts=3, window_seconds=60.0)
    for _ in range(3):
        limiter.check_allowed("ip:user")
        limiter.record_failure("ip:user")
    with pytest.raises(HTTPException) as exc:
        limiter.check_allowed("ip:user")
    assert exc.value.status_code == 429
    limiter.reset("ip:user")
    limiter.check_allowed("ip:user")


def test_viewer_gets_403_on_investigate_alert() -> None:
    viewer = CurrentUser(user_id=1, email="viewer@example.com", display_name="Viewer", role="viewer")
    token = create_access_token(viewer, secret=_TEST_SECRET)
    client = TestClient(create_app())
    with patch("cva.auth.get_settings") as mock_settings:
        mock_settings.return_value.jwt_secret = _TEST_SECRET
        resp = client.post(
            "/api/alerts/1/investigate",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 403


def test_investigate_alert_maps_rate_limit_to_429() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from cva.providers.base import RateLimitError
    from cva.sa_db import get_db_session

    approver = CurrentUser(
        user_id=2, email="approver@example.com", display_name="Approver", role="approver"
    )
    token = create_access_token(approver, secret=_TEST_SECRET)
    app = create_app()

    fake_db = MagicMock()
    fake_db.get.side_effect = [
        SimpleNamespace(
            alert_id=66,
            parent_asin="B09RB75CNL",
            complaint_type="wrong_missing_item",
            period_month=__import__("datetime").date(2023, 3, 1),
        ),
        SimpleNamespace(parent_asin="B09RB75CNL", title="Twinings Tea", brand="Twinings"),
    ]
    app.dependency_overrides[get_db_session] = lambda: (yield fake_db)
    client = TestClient(app)

    with (
        patch("cva.auth.get_settings") as mock_settings,
        patch("cva.api.app.get_conn"),
        patch("cva.api.app.get_embedding_provider"),
        patch("cva.api.app.retrieve_evidence", side_effect=RateLimitError("quota exceeded")),
    ):
        mock_settings.return_value.jwt_secret = _TEST_SECRET
        resp = client.post(
            "/api/alerts/66/investigate",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 429
    assert "rate limit" in resp.json()["detail"].lower()
