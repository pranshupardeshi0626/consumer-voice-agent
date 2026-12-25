"""Tests for Phase 8 Auth/RBAC, server-side permission checks, and UI API-only invariant."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from cva.api.app import create_app
from cva.auth import CurrentUser, create_access_token, hash_password, verify_password
from cva.mcp_server.tools import ApprovalRequiredError

_TEST_SECRET = "test-jwt-secret-with-at-least-32-bytes-123456"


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
