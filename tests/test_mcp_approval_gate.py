"""Tests for Phase 7 MCP server surface and code-enforced human approval gate."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Self

import pytest

from cva.mcp_server.server import create_mcp_server
from cva.mcp_server.tools import ApprovalRequiredError, create_ticket_gated


class _FakeCursor:
    def __init__(
        self,
        approval_row: dict[str, Any] | None,
        existing_ticket: dict[str, Any] | None = None,
        latest_approval: dict[str, Any] | None = None,
        valid_review_ids: set[int] | None = None,
    ) -> None:
        self.approval_row = approval_row
        self.existing_ticket = existing_ticket
        self.latest_approval = latest_approval
        self.valid_review_ids = {149013} if valid_review_ids is None else valid_review_ids
        self._last_result: dict[str, Any] | None = None
        self.inserted_tickets: list[tuple[Any, ...]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.lower().split())
        if "from approvals a" in norm:
            self._last_result = self.approval_row and {
                "recommendation_json": {}, **self.approval_row
            }
        elif "from approvals where investigation_id" in norm:
            self._last_result = self.latest_approval or (
                {"approval_id": self.approval_row["approval_id"], "decision": self.approval_row["decision"]}
                if self.approval_row
                else None
            )
        elif "select 1 from reviews where review_id" in norm:
            self._last_result = {"ok": 1} if int(params[0]) in self.valid_review_ids else None
        elif "select 1 from fda_recalls where recall_number" in norm:
            self._last_result = None
        elif "from tickets where investigation_id" in norm:
            self._last_result = self.existing_ticket
        elif "insert into tickets" in norm:
            self.inserted_tickets.append(params)
            self._last_result = {
                "ticket_id": 42,
                "approval_id": params[0],
                "investigation_id": params[1],
                "parent_asin": params[2],
                "title": params[3],
                "priority": params[5],
                "status": "open",
                "created_at": datetime(2023, 9, 1, 12, 0, 0),
            }
        else:
            self._last_result = None

    def fetchone(self) -> dict[str, Any] | None:
        return self._last_result


class _FakeConn:
    def __init__(
        self,
        approval_row: dict[str, Any] | None,
        existing_ticket: dict[str, Any] | None = None,
        latest_approval: dict[str, Any] | None = None,
    ) -> None:
        self.cur = _FakeCursor(approval_row, existing_ticket, latest_approval)
        self.committed = False

    def cursor(self) -> _FakeCursor:
        return self.cur

    def commit(self) -> None:
        self.committed = True


def test_mcp_server_exposes_only_four_allowed_tools_and_no_approval_tool() -> None:
    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"search_reviews", "get_trend", "compare_products", "create_ticket"}
    create = next(t for t in tools if t.name == "create_ticket")
    schema = create.model_dump(by_alias=True)["inputSchema"]
    assert set(schema["properties"]) == {"approval_id"}
    # Explicitly confirm zero approval-writing tools exist
    assert not any("approve" in n or "approval" in n for n in names)


@pytest.mark.parametrize("bad_id", [None, 0, -5, True])
def test_create_ticket_blocks_invalid_approval_id(bad_id: Any) -> None:
    conn = _FakeConn(approval_row=None)
    with pytest.raises(ApprovalRequiredError):
        create_ticket_gated(conn, approval_id=bad_id)  # type: ignore[arg-type]
    assert conn.cur.inserted_tickets == []


def test_create_ticket_blocks_missing_approval_record() -> None:
    conn = _FakeConn(approval_row=None)
    with pytest.raises(ApprovalRequiredError, match="does not exist"):
        create_ticket_gated(conn, approval_id=999)
    assert conn.cur.inserted_tickets == []


@pytest.mark.parametrize("decision", ["rejected", "needs_evidence"])
def test_create_ticket_blocks_non_approved_decisions(decision: str) -> None:
    conn = _FakeConn(
        approval_row={
            "approval_id": 5,
            "investigation_id": 1,
            "alert_id": None,
            "decision": decision,
            "decided_by": "ananya",
            "decision_source": "human_ui",
            "parent_asin": "B00347UJQQ",
        }
    )
    with pytest.raises(ApprovalRequiredError, match=decision):
        create_ticket_gated(conn, approval_id=5)
    assert conn.cur.inserted_tickets == []


@pytest.mark.parametrize("source", ["agent", "mcp", "system", ""])
def test_create_ticket_blocks_non_human_decision_source(source: str) -> None:
    conn = _FakeConn(
        approval_row={
            "approval_id": 6,
            "investigation_id": 1,
            "alert_id": None,
            "decision": "approved",
            "decided_by": "ananya",
            "decision_source": source,
            "parent_asin": "B00347UJQQ",
        }
    )
    with pytest.raises(ApprovalRequiredError, match="decision_source"):
        create_ticket_gated(conn, approval_id=6)


@pytest.mark.parametrize("decider", ["", "agent", "LLM", "bot", "system"])
def test_create_ticket_blocks_agent_decided_by_names(decider: str) -> None:
    conn = _FakeConn(
        approval_row={
            "approval_id": 7,
            "investigation_id": 1,
            "alert_id": None,
            "decision": "approved",
            "decided_by": decider,
            "decision_source": "human_ui",
            "parent_asin": "B00347UJQQ",
        }
    )
    with pytest.raises(ApprovalRequiredError, match="human reviewer"):
        create_ticket_gated(conn, approval_id=7)


def test_create_ticket_succeeds_for_human_approval_and_is_idempotent() -> None:
    approval = {
        "approval_id": 10,
        "investigation_id": 1,
        "alert_id": None,
        "decision": "approved",
        "decided_by": "qa_lead_priya",
        "decision_source": "human_ui",
        "parent_asin": "B00347UJQQ",
        "recommendation_json": {
            "headline": "Inspect seal line",
            "recommended_action": "Check recent packaging batch.",
            "urgency": "high",
            "cited_sources": ["REV:149013"],
        },
    }
    conn = _FakeConn(approval_row=approval)
    t1 = create_ticket_gated(
        conn,
        approval_id=10,
    )
    assert t1["ticket_id"] == 42
    # The ticket carries exactly what the human approved
    assert conn.cur.inserted_tickets[0][3:6] == (
        "Inspect seal line",
        "Check recent packaging batch.",
        "high",
    )
    assert t1["already_existed"] is False
    assert conn.committed is True

    # Re-calling with same approval_id returns existing ticket without inserting again
    existing = {
        "ticket_id": 42,
        "approval_id": 10,
        "investigation_id": 1,
        "parent_asin": "B00347UJQQ",
        "title": "Inspect seal line",
        "priority": "high",
        "status": "open",
        "created_at": datetime(2023, 9, 1, 12, 0, 0),
    }
    conn2 = _FakeConn(approval_row=approval, existing_ticket=existing)
    t2 = create_ticket_gated(conn2, approval_id=10)
    assert t2["already_existed"] is True
    assert conn2.cur.inserted_tickets == []


def test_create_ticket_blocks_superseded_approval() -> None:
    older_approved = {
        "approval_id": 10,
        "investigation_id": 1,
        "alert_id": None,
        "decision": "approved",
        "decided_by": "qa_lead_priya",
        "decision_source": "human_ui",
        "parent_asin": "B00347UJQQ",
    }
    newer_rejected = {"approval_id": 11, "decision": "rejected"}
    conn = _FakeConn(approval_row=older_approved, latest_approval=newer_rejected)
    with pytest.raises(ApprovalRequiredError, match="superseded"):
        create_ticket_gated(conn, approval_id=10)
    assert conn.cur.inserted_tickets == []


def test_create_ticket_rejects_unknown_cited_sources() -> None:
    approval = {
        "approval_id": 10,
        "investigation_id": 1,
        "alert_id": None,
        "decision": "approved",
        "decided_by": "qa_lead_priya",
        "decision_source": "human_ui",
        "parent_asin": "B00347UJQQ",
        "recommendation_json": {"urgency": "low", "cited_sources": ["REV:999999999"]},
    }
    conn = _FakeConn(approval_row=approval)
    with pytest.raises(ValueError, match="cited_sources"):
        create_ticket_gated(
            conn,
            approval_id=10,
        )
    assert conn.cur.inserted_tickets == []


def test_simultaneous_approvals_only_latest_decision_can_mint_ticket() -> None:
    """Two concurrent threads race on approval_id=10 (approved) vs 11 (rejected); only latest wins."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)
    older_approved = {
        "approval_id": 10,
        "investigation_id": 1,
        "alert_id": None,
        "decision": "approved",
        "decided_by": "approver_a",
        "decision_source": "human_ui",
        "parent_asin": "B00347UJQQ",
    }
    newer_rejected = {
        "approval_id": 11,
        "investigation_id": 1,
        "alert_id": None,
        "decision": "rejected",
        "decided_by": "approver_b",
        "decision_source": "human_ui",
        "parent_asin": "B00347UJQQ",
    }

    def attempt(row: dict[str, Any]) -> str:
        barrier.wait()
        conn = _FakeConn(approval_row=row, latest_approval={"approval_id": 11, "decision": "rejected"})
        try:
            create_ticket_gated(conn, approval_id=row["approval_id"])
            return "created"
        except ApprovalRequiredError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, [older_approved, newer_rejected]))
    assert results == ["blocked", "blocked"]
