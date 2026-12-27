"""Sends alerts and tickets to Slack through a retrying outbox."""

from __future__ import annotations

from typing import Any

import psycopg
import requests

from cva.config import Settings
from cva.db import get_conn
from cva.detection.engine import RULE_VERSION
from cva.logging_utils import get_json_logger

MAX_ATTEMPTS = 5
TIMEOUT_SECONDS = 15

logger = get_json_logger("cva.worker")


class DeliveryError(RuntimeError):
    """Delivery failed. The message is safe to store: it never contains URLs or credentials."""


def queue_notifications(conn: psycopg.Connection) -> None:
    """Queue anything new. The unique key means nothing is ever queued twice."""
    # Only recent months, so importing old history does not flood the channel.
    # Critical is sent even after a person acted, because the problem may have grown since.
    conn.execute(
        """
        INSERT INTO notifications (channel, kind, ref_id)
        SELECT 'slack', CASE alert_severity WHEN 'critical' THEN 'alert_critical'
                                            ELSE 'alert' END, alert_id
        FROM alerts
        WHERE rule_version = %s AND (status = 'open' OR alert_severity = 'critical')
          AND period_month >= date_trunc('month', NOW()) - INTERVAL '1 month'
        ON CONFLICT DO NOTHING
        """,
        (RULE_VERSION,),
    )
    conn.execute(
        "INSERT INTO notifications (channel, kind, ref_id) SELECT 'slack', 'ticket', ticket_id"
        " FROM tickets WHERE created_at > NOW() - INTERVAL '7 days' ON CONFLICT DO NOTHING"
    )
    conn.commit()


def _claim(conn: psycopg.Connection) -> dict[str, Any] | None:
    """Take one due notification and schedule its retry first, in case this process dies."""
    row = conn.execute(
        """
        UPDATE notifications SET attempts = attempts + 1,
               next_attempt_at = NOW() + make_interval(mins => (2 ^ attempts)::int)
        WHERE notification_id = (
            SELECT notification_id FROM notifications
            WHERE status = 'pending' AND next_attempt_at <= NOW()
            ORDER BY notification_id FOR UPDATE SKIP LOCKED LIMIT 1)
        RETURNING *
        """
    ).fetchone()
    conn.commit()
    return row


def _slack_escape(text: Any) -> str:
    """Stop product names or AI text from creating links or @channel mentions."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _post(url: str, payload: dict[str, Any]) -> None:
    try:
        resp = requests.post(url, json=payload, timeout=TIMEOUT_SECONDS, allow_redirects=False)
    except requests.RequestException as exc:
        raise DeliveryError(type(exc).__name__) from None
    if not 200 <= resp.status_code < 300:
        raise DeliveryError(f"HTTP {resp.status_code}")


def _load(conn: psycopg.Connection, note: dict[str, Any]) -> dict[str, Any]:
    if note["kind"] == "ticket":
        sql = (
            "SELECT t.*, p.title AS product_title FROM tickets t JOIN products p"
            " USING (parent_asin) WHERE t.ticket_id = %s"
        )
    else:
        sql = (
            "SELECT a.*, p.title AS product_title FROM alerts a JOIN products p"
            " USING (parent_asin) WHERE a.alert_id = %s"
        )
    row = conn.execute(sql, (note["ref_id"],)).fetchone()
    conn.commit()
    if row is None:
        raise DeliveryError("The alert or ticket no longer exists")
    return row


def _send_slack(settings: Settings, note: dict[str, Any], row: dict[str, Any]) -> None:
    product = _slack_escape(row["product_title"][:120])
    if note["kind"] == "ticket":
        text = (
            f":ticket: *Ticket #{row['ticket_id']}: {_slack_escape(row['title'])}*\n"
            f"{product}\nPriority: {row['priority']} | "
            f"Owner: {_slack_escape(row['owner_team'] or 'Unassigned')} | Due: {row['due_date']}"
        )
    else:
        kind = row["complaint_type"].replace("_", " ")
        text = (
            f":rotating_light: *{row['alert_severity'].title()} alert #{row['alert_id']}: {kind}*\n"
            f"{product}\n{row['complaint_count']} of {row['total_reviews']} reviews in "
            f"{row['period_month']:%B %Y}. Needs human review."
        )
        if row["status"] != "open":
            text += f" Current status: {row['status'].replace('_', ' ')}."
    if settings.app_url:
        text += f"\n<{settings.app_url}|Open Control Tower>"
    _post(settings.slack_webhook_url, {"text": text})


def send_notifications(settings: Settings, *, limit: int = 20) -> int:
    """Queue and deliver up to `limit` notifications. Returns how many were sent."""
    if not settings.slack_webhook_url:
        return 0
    sent = 0
    with get_conn(settings) as conn:
        queue_notifications(conn)
        for _ in range(limit):
            note = _claim(conn)
            if note is None:
                break
            try:
                _send_slack(settings, note, _load(conn, note))
            except Exception as exc:  # noqa: BLE001 - one bad message must not stop the others
                conn.rollback()
                message = str(exc) if isinstance(exc, DeliveryError) else type(exc).__name__
                conn.execute(
                    "UPDATE notifications SET error_message = %s, status ="
                    " CASE WHEN attempts >= %s THEN 'failed' ELSE 'pending' END"
                    " WHERE notification_id = %s",
                    (message, MAX_ATTEMPTS, note["notification_id"]),
                )
                logger.warning(
                    "notification_failed",
                    extra={"structured": {"id": note["notification_id"], "error": message}},
                )
            else:
                conn.execute(
                    "UPDATE notifications SET status = 'sent', sent_at = NOW(),"
                    " error_message = NULL WHERE notification_id = %s",
                    (note["notification_id"],),
                )
                sent += 1
            conn.commit()
    return sent
