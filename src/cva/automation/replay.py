"""Idempotent month-by-month historical replay, weekly brief generation, and job retry logging.

IMPORTANT: Amazon dataset ends September 2023 — this is historical replay, not live monitoring.
"""

from __future__ import annotations

import calendar
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, TypeVar

import psycopg
from apscheduler.schedulers.background import BackgroundScheduler
from psycopg.types.json import Jsonb

from cva.config import Settings
from cva.db import get_conn
from cva.detection.engine import RULE_VERSION, DetectionConfig, run_detection, shift_month
from cva.tagging.pipeline import PROMPT_VERSION

# b1.1: counts only alerts raised by the current detection rules.
BRIEF_VERSION = "b1.1"
T = TypeVar("T")


@dataclass
class ReplayMonthResult:
    period_month: date
    metrics_upserted: int
    alerts_inserted: int
    alerts_deduplicated: int
    briefs_created: int
    briefs_deduplicated: int


def iter_months(start_month: date, end_month: date) -> list[date]:
    """Return inclusive list of YYYY-MM-01 dates from start_month to end_month."""
    cur = date(start_month.year, start_month.month, 1)
    end = date(end_month.year, end_month.month, 1)
    out: list[date] = []
    while cur <= end:
        out.append(cur)
        cur = shift_month(cur, 1)
    return out


def iter_weeks_in_month(period_month: date) -> list[tuple[date, date]]:
    """Split a calendar month into non-overlapping <=7-day (week_start, week_end) windows."""
    last_day = calendar.monthrange(period_month.year, period_month.month)[1]
    month_end = date(period_month.year, period_month.month, last_day)
    windows: list[tuple[date, date]] = []
    cur = date(period_month.year, period_month.month, 1)
    while cur <= month_end:
        w_end = min(month_end, cur + timedelta(days=6))
        windows.append((cur, w_end))
        cur = w_end + timedelta(days=1)
    return windows


def run_with_retry_and_logging(
    conn: psycopg.Connection,
    *,
    job_name: str,
    idempotency_key: str,
    fn: Callable[[], dict[str, Any]],
    max_attempts: int = 3,
    base_delay_seconds: float = 0.25,
) -> tuple[int, dict[str, Any]]:
    """Execute a job with bounded retries and persist its audit row in `job_runs`."""
    t0 = time.monotonic()
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO job_runs (job_name, idempotency_key, status, attempts)
            VALUES (%s, %s, 'running', 1)
            RETURNING job_run_id
            """,
            (job_name, idempotency_key),
        )
        job_run_id = int(cur.fetchone()["job_run_id"])
    conn.commit()

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            details = fn()
            duration_ms = int((time.monotonic() - t0) * 1000)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE job_runs
                    SET status = 'completed',
                        attempts = %s,
                        duration_ms = %s,
                        details_json = %s,
                        error_message = NULL,
                        finished_at = NOW()
                    WHERE job_run_id = %s
                    """,
                    (attempt, duration_ms, Jsonb(details), job_run_id),
                )
            conn.commit()
            return job_run_id, details
        except Exception as exc:  # noqa: BLE001 - log & retry any transient job error
            last_exc = exc
            conn.rollback()
            if attempt < max_attempts:
                time.sleep(base_delay_seconds * (2 ** (attempt - 1)))

    duration_ms = int((time.monotonic() - t0) * 1000)
    err_msg = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unknown error"
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE job_runs
            SET status = 'failed',
                attempts = %s,
                duration_ms = %s,
                error_message = %s,
                finished_at = NOW()
            WHERE job_run_id = %s
            """,
            (max_attempts, duration_ms, err_msg[:1000], job_run_id),
        )
    conn.commit()
    raise RuntimeError(f"Job {job_name!r} failed after {max_attempts} attempts: {err_msg}") from last_exc


def generate_weekly_brief(
    conn: psycopg.Connection,
    *,
    week_start: date,
    week_end: date,
    period_month: date,
    brief_version: str = BRIEF_VERSION,
    rule_version: str = RULE_VERSION,
) -> tuple[int | None, bool]:
    """Build and idempotently insert a factual weekly brief from real DB rows only.

    Returns (brief_id_if_inserted, created_bool).
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*) AS total_reviews,
                   COUNT(*) FILTER (WHERE rating <= 2.0) AS low_1_2,
                   ROUND(AVG(rating)::numeric, 2)::float AS avg_rating
            FROM reviews
            WHERE review_at::date BETWEEN %s AND %s
            """,
            (week_start, week_end),
        )
        totals = cur.fetchone()
        total_reviews = int(totals["total_reviews"])
        low_1_2 = int(totals["low_1_2"])
        avg_rating = float(totals["avg_rating"]) if totals["avg_rating"] is not None else None

        cur.execute(
            """
            SELECT r.parent_asin, p.brand, COUNT(*) AS neg_cnt
            FROM reviews r
            JOIN products p ON p.parent_asin = r.parent_asin
            WHERE r.review_at::date BETWEEN %s AND %s
              AND r.rating <= 2.0
            GROUP BY r.parent_asin, p.brand
            ORDER BY neg_cnt DESC, r.parent_asin ASC
            LIMIT 5
            """,
            (week_start, week_end),
        )
        top_products = list(cur.fetchall())

        cur.execute(
            """
            SELECT alert_id, parent_asin, complaint_type, alert_severity, complaint_count
            FROM alerts
            WHERE period_month = %s AND rule_version = %s
            ORDER BY complaint_count DESC
            """,
            (period_month, rule_version),
        )
        month_alerts = list(cur.fetchall())

        cur.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE l.applies_to_product = TRUE) AS matched,
                COUNT(*) FILTER (WHERE l.applies_to_product = FALSE) AS contextual
            FROM product_recall_links l
            JOIN fda_recalls f ON f.recall_number = l.recall_number
            WHERE f.recall_initiation_date IS NULL OR f.recall_initiation_date <= %s
            """,
            (week_end,),
        )
        fda_counts = cur.fetchone()

    matched_fda = int(fda_counts["matched"])
    contextual_fda = int(fda_counts["contextual"])
    headline = (
        f"Replay Week {week_start.isoformat()} to {week_end.isoformat()}: "
        f"{total_reviews} reviews ({low_1_2} at 1–2★), {len(month_alerts)} monthly alerts"
    )
    lines = [
        "**Historical replay:** Amazon Reviews 2023 data ends in September 2023 (not live monitoring).",
        "",
        f"- **Reviews observed:** {total_reviews} (1–2★: {low_1_2}, avg rating: {avg_rating if avg_rating is not None else 'n/a'})",
        f"- **Alerts for {period_month.isoformat()}:** {len(month_alerts)}",
        f"- **openFDA recalls as of {week_end.isoformat()}:** {matched_fda} verified matches, {contextual_fda} contextual-only (do NOT apply)",
    ]
    if top_products:
        lines.append("- **Products with most 1–2★ reviews this week:**")
        for tp in top_products:
            lines.append(f"  - `{tp['parent_asin']}` ({tp['brand'] or '—'}): {tp['neg_cnt']} low-rating reviews")
    else:
        lines.append("- No 1–2★ reviews recorded in this week window.")

    stats_payload = {
        "total_reviews": total_reviews,
        "low_rating_1_2": low_1_2,
        "avg_rating": avg_rating,
        "month_alert_count": len(month_alerts),
        "verified_fda_matches": matched_fda,
        "contextual_fda_recalls": contextual_fda,
        "top_products": [dict(tp) for tp in top_products],
    }

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO weekly_briefs (
                week_start, week_end, period_month, brief_version,
                headline, summary_md, stats_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (week_start, week_end, brief_version) DO NOTHING
            RETURNING brief_id
            """,
            (
                week_start,
                week_end,
                period_month,
                brief_version,
                headline,
                "\n".join(lines),
                Jsonb(stats_payload),
            ),
        )
        row = cur.fetchone()
    conn.commit()
    if row is None:
        return None, False
    return int(row["brief_id"]), True


def replay_month(
    conn: psycopg.Connection,
    *,
    period_month: date,
    config: DetectionConfig,
    model: str,
    prompt_version: str = PROMPT_VERSION,
) -> ReplayMonthResult:
    """Replay one historical calendar month idempotently (detection + weekly briefs + job log)."""
    idemp_key = f"replay_month:{period_month.isoformat()}:{config.rule_version}:{model}"

    def _work() -> dict[str, Any]:
        det_summary, _ = run_detection(
            conn,
            config=config,
            model=model,
            prompt_version=prompt_version,
            as_of_month=period_month,
            target_month=period_month,
        )
        briefs_created = 0
        briefs_dedup = 0
        for w_start, w_end in iter_weeks_in_month(period_month):
            _, created = generate_weekly_brief(
                conn,
                week_start=w_start,
                week_end=w_end,
                period_month=period_month,
                rule_version=config.rule_version,
            )
            if created:
                briefs_created += 1
            else:
                briefs_dedup += 1
        return {
            "period_month": period_month.isoformat(),
            "metrics_upserted": det_summary.metrics_upserted,
            "alerts_inserted": det_summary.alerts_inserted,
            "alerts_deduplicated": det_summary.alerts_deduplicated,
            "briefs_created": briefs_created,
            "briefs_deduplicated": briefs_dedup,
        }

    _, details = run_with_retry_and_logging(
        conn,
        job_name="historical_replay_month",
        idempotency_key=idemp_key,
        fn=_work,
    )
    return ReplayMonthResult(
        period_month=period_month,
        metrics_upserted=int(details["metrics_upserted"]),
        alerts_inserted=int(details["alerts_inserted"]),
        alerts_deduplicated=int(details["alerts_deduplicated"]),
        briefs_created=int(details["briefs_created"]),
        briefs_deduplicated=int(details["briefs_deduplicated"]),
    )


def create_replay_scheduler(
    settings: Settings,
    months: list[date],
    *,
    interval_seconds: int = 5,
    on_result: Callable[[ReplayMonthResult], None] | None = None,
) -> BackgroundScheduler:
    """Create an APScheduler job stepping sequentially through historical months."""
    scheduler = BackgroundScheduler()
    queue = list(months)
    cfg = DetectionConfig.from_settings(settings)

    def _tick() -> None:
        if not queue:
            scheduler.shutdown(wait=False)
            return
        month = queue.pop(0)
        with get_conn(settings) as conn:
            res = replay_month(
                conn,
                period_month=month,
                config=cfg,
                model=settings.llm_model,
            )
        if on_result:
            on_result(res)

    scheduler.add_job(_tick, "interval", seconds=interval_seconds, id="historical_replay")
    return scheduler
