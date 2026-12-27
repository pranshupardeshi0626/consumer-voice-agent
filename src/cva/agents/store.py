"""Persistence helpers for Phase 6 investigation traces."""

from __future__ import annotations

from datetime import date
from typing import Any

import psycopg
from psycopg.types.json import Jsonb


def save_investigation(
    conn: psycopg.Connection,
    *,
    parent_asin: str,
    complaint_type: str,
    period_month: date | None,
    state: dict[str, Any],
    alert_id: int | None = None,
    commit: bool = True,
) -> int:
    """Save final investigation state and return investigation_id."""
    writer_out = state.get("writer_output") or {}
    outcome = writer_out.get("outcome")
    status = "supported" if outcome == "action_recommended" else "insufficient_evidence"

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO investigations (
                alert_id, parent_asin, complaint_type, period_month,
                status, retries_used, steps_used,
                findings_json, checker_json, recommendation_json, trace_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING investigation_id
            """,
            (
                alert_id,
                parent_asin,
                complaint_type,
                period_month,
                status,
                int(state.get("retries_used", 0)),
                int(state.get("steps_used", 0)),
                Jsonb(state.get("investigator_output") or {}),
                Jsonb(state.get("checker_output") or {}),
                Jsonb(writer_out),
                Jsonb(state.get("trace") or []),
            ),
        )
        inv_id = int(cur.fetchone()["investigation_id"])
    if commit:
        conn.commit()
    return inv_id
