"""Deterministic monthly complaint metrics and configurable spike-alert engine (zero LLM)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import comb
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from cva.config import Settings
from cva.tagging.pipeline import PROMPT_VERSION

# r1.1: baselines need fully tagged months; single safety reports alert for human review.
RULE_VERSION = "r1.1"
SAFETY_TYPE = "safety_illness"
# Tagging targets 1-3 star reviews, so coverage is measured against those only.
TAGGING_MAX_RATING = 3.0


@dataclass(frozen=True)
class DetectionConfig:
    min_count: int = 5
    min_relative_rise: float = 0.50
    min_share_delta: float = 0.05
    baseline_months: int = 3
    rule_version: str = RULE_VERSION
    safety_min_count: int = 1
    min_tag_coverage: float = 0.95

    @classmethod
    def from_settings(cls, settings: Settings) -> DetectionConfig:
        return cls(
            min_count=settings.alert_min_count,
            min_relative_rise=settings.alert_min_relative_rise,
            min_share_delta=settings.alert_min_share_delta,
            baseline_months=settings.alert_baseline_months,
            safety_min_count=settings.alert_safety_min_count,
            min_tag_coverage=settings.alert_min_tag_coverage,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_count": self.min_count,
            "min_relative_rise": self.min_relative_rise,
            "min_share_delta": self.min_share_delta,
            "baseline_months": self.baseline_months,
            "rule_version": self.rule_version,
            "safety_min_count": self.safety_min_count,
            "min_tag_coverage": self.min_tag_coverage,
        }


@dataclass(frozen=True)
class MonthlyMetricRow:
    parent_asin: str
    period_month: date
    complaint_type: str
    total_reviews: int
    tagged_reviews: int
    complaint_count: int
    complaint_share: float
    baseline_months: int
    baseline_avg_count: float
    baseline_avg_share: float
    relative_rise: float | None
    share_delta: float
    # Fisher exact test: chance of a complaint share this high if nothing had changed
    p_value: float = 1.0
    # False when this month or any baseline month is under-tagged (its zeros are not real zeros)
    baseline_complete: bool = True


@dataclass(frozen=True)
class AlertCandidate:
    parent_asin: str
    complaint_type: str
    period_month: date
    rule_version: str
    alert_severity: str
    complaint_count: int
    total_reviews: int
    complaint_share: float
    baseline_avg_count: float
    baseline_avg_share: float
    relative_rise: float | None
    share_delta: float
    thresholds: dict[str, Any]
    p_value: float | None = None


@dataclass
class DetectionSummary:
    metrics_computed: int = 0
    metrics_upserted: int = 0
    alerts_triggered: int = 0
    alerts_inserted: int = 0
    alerts_deduplicated: int = 0
    metrics_incomplete_baseline: int = 0


def shift_month(d: date, delta_months: int) -> date:
    """Shift a YYYY-MM-01 date by delta_months calendar months."""
    total = d.year * 12 + (d.month - 1) + delta_months
    year, month_idx = divmod(total, 12)
    return date(year, month_idx + 1, 1)


def fisher_p_value(count: int, total: int, base_count: int, base_total: int) -> float:
    """One-sided Fisher exact test that this month's complaint share is above the baseline's.

    Exact at any sample size, unlike a percentage rise, which looks dramatic on small counts.
    """
    everyone, complaints = total + base_total, count + base_count
    worse = sum(
        comb(complaints, k) * comb(everyone - complaints, total - k)
        for k in range(count, min(total, complaints) + 1)
    )
    return worse / comb(everyone, total)


def classify_alert_severity(
    *,
    complaint_type: str,
    complaint_count: int,
    relative_rise: float | None,
    safety_critical_count: int = 5,
) -> str:
    """Deterministic severity rating for raised alerts."""
    if complaint_type == SAFETY_TYPE:
        # Isolated reports are "high" (review needed); a cluster is "critical".
        return "critical" if complaint_count >= safety_critical_count else "high"
    if complaint_count >= 10 or (relative_rise is not None and relative_rise >= 1.5):
        return "high"
    return "warning"


def compute_monthly_metrics(
    *,
    totals_by_product_month: dict[tuple[str, date], tuple[int, int]],
    counts_by_key: dict[tuple[str, date, str], int],
    baseline_months: int = 3,
    coverage_by_product_month: dict[tuple[str, date], float] | None = None,
    min_tag_coverage: float = 0.95,
) -> list[MonthlyMetricRow]:
    """Compute monthly complaint counts, shares, and calendar-month trailing baselines.

    Missing calendar months in the trailing baseline window are explicitly treated as 0
    (avoiding the classic SQL LAG bug that skips zero-complaint months).

    coverage_by_product_month is the tagged fraction of reviews eligible for tagging. Months
    absent from it had nothing to tag and count as covered.
    """
    if baseline_months < 1:
        raise ValueError("baseline_months must be >= 1")

    coverage = coverage_by_product_month or {}
    rows: list[MonthlyMetricRow] = []
    for (asin, period_month, complaint_type), count in sorted(counts_by_key.items()):
        if complaint_type == "no_complaint" or count <= 0:
            continue

        total_reviews, tagged_reviews = totals_by_product_month.get((asin, period_month), (0, 0))
        if total_reviews <= 0:
            continue

        share = count / total_reviews

        # True trailing N calendar months: [m-1, m-2, ..., m-N]
        prev_counts: list[int] = []
        prev_shares: list[float] = []
        prev_total = 0
        for k in range(1, baseline_months + 1):
            prev_m = shift_month(period_month, -k)
            p_count = counts_by_key.get((asin, prev_m, complaint_type), 0)
            p_total, _ = totals_by_product_month.get((asin, prev_m), (0, 0))
            p_share = (p_count / p_total) if p_total > 0 else 0.0
            prev_counts.append(p_count)
            prev_total += p_total
            prev_shares.append(p_share)

        base_avg_count = sum(prev_counts) / baseline_months
        base_avg_share = sum(prev_shares) / baseline_months
        relative_rise = ((count - base_avg_count) / base_avg_count) if base_avg_count > 0 else None
        share_delta = share - base_avg_share
        baseline_complete = all(
            coverage.get((asin, shift_month(period_month, -k)), 1.0) >= min_tag_coverage
            for k in range(baseline_months + 1)
        )
        if coverage_by_product_month is not None:
            # A month without reviews is missing data, for example before a product's first import
            baseline_complete = baseline_complete and all(
                (asin, shift_month(period_month, -k)) in totals_by_product_month
                for k in range(1, baseline_months + 1)
            )

        rows.append(
            MonthlyMetricRow(
                parent_asin=asin,
                period_month=period_month,
                complaint_type=complaint_type,
                total_reviews=total_reviews,
                tagged_reviews=tagged_reviews,
                complaint_count=count,
                complaint_share=round(share, 6),
                baseline_months=baseline_months,
                baseline_avg_count=round(base_avg_count, 4),
                baseline_avg_share=round(base_avg_share, 6),
                relative_rise=round(relative_rise, 4) if relative_rise is not None else None,
                share_delta=round(share_delta, 6),
                p_value=fisher_p_value(count, total_reviews, sum(prev_counts), prev_total),
                baseline_complete=baseline_complete,
            )
        )
    return rows


def evaluate_alerts(
    metrics: list[MonthlyMetricRow],
    config: DetectionConfig,
    *,
    target_month: date | None = None,
) -> list[AlertCandidate]:
    """Apply configurable spike rules deterministically (zero LLM)."""
    alerts: list[AlertCandidate] = []
    for m in metrics:
        if target_month is not None and m.period_month != target_month:
            continue
        if m.complaint_type == SAFETY_TYPE:
            # Possible harm is never averaged away: no baseline, share, or rise test applies.
            if m.complaint_count < config.safety_min_count:
                continue
        else:
            if not m.baseline_complete:
                continue
            if m.complaint_count < config.min_count:
                continue
            if m.share_delta < config.min_share_delta:
                continue
            # If baseline is zero, meeting min_count + min_share_delta flags a new-onset spike.
            if m.baseline_avg_count > 0 and (
                m.relative_rise is None or m.relative_rise < config.min_relative_rise
            ):
                continue

        alerts.append(
            AlertCandidate(
                parent_asin=m.parent_asin,
                complaint_type=m.complaint_type,
                period_month=m.period_month,
                rule_version=config.rule_version,
                alert_severity=classify_alert_severity(
                    complaint_type=m.complaint_type,
                    complaint_count=m.complaint_count,
                    relative_rise=m.relative_rise,
                    safety_critical_count=config.min_count,
                ),
                complaint_count=m.complaint_count,
                total_reviews=m.total_reviews,
                complaint_share=m.complaint_share,
                baseline_avg_count=m.baseline_avg_count,
                baseline_avg_share=m.baseline_avg_share,
                relative_rise=m.relative_rise,
                share_delta=m.share_delta,
                thresholds=config.to_dict(),
                p_value=None if m.complaint_type == SAFETY_TYPE else m.p_value,
            )
        )
    return alerts


def load_counts_from_db(
    conn: psycopg.Connection,
    *,
    model: str,
    prompt_version: str = PROMPT_VERSION,
    as_of_month: date | None = None,
) -> tuple[dict[tuple[str, date], tuple[int, int]], dict[tuple[str, date, str], int]]:
    """Fetch review totals (denominator) and complaint tag counts from PostgreSQL.

    If as_of_month is set (for historical replay), ignores reviews strictly after as_of_month.
    """
    date_filter = "WHERE r.review_month <= %s" if as_of_month is not None else ""
    params_totals: list[Any] = [prompt_version, model]
    if as_of_month is not None:
        params_totals.append(as_of_month)

    totals: dict[tuple[str, date], tuple[int, int]] = {}
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT r.parent_asin, r.review_month,
                   COUNT(*) AS total_reviews,
                   COUNT(t.review_id) AS tagged_reviews
            FROM reviews r
            LEFT JOIN review_tags t
              ON t.review_id = r.review_id
             AND t.prompt_version = %s
             AND t.model = %s
            {date_filter}
            GROUP BY r.parent_asin, r.review_month
            """,
            params_totals,
        )
        for row in cur.fetchall():
            totals[(row["parent_asin"], row["review_month"])] = (
                int(row["total_reviews"]),
                int(row["tagged_reviews"]),
            )

    params_counts: list[Any] = [prompt_version, model]
    extra_clause = ""
    if as_of_month is not None:
        extra_clause = "AND r.review_month <= %s"
        params_counts.append(as_of_month)

    counts: dict[tuple[str, date, str], int] = {}
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT r.parent_asin, r.review_month, t.complaint_type, COUNT(*) AS cnt
            FROM review_tags t
            JOIN reviews r ON r.review_id = t.review_id
            WHERE t.prompt_version = %s
              AND t.model = %s
              AND t.complaint_type <> 'no_complaint'
              {extra_clause}
            GROUP BY r.parent_asin, r.review_month, t.complaint_type
            """,
            params_counts,
        )
        for row in cur.fetchall():
            counts[(row["parent_asin"], row["review_month"], row["complaint_type"])] = int(
                row["cnt"]
            )

    return totals, counts


def load_tag_coverage(
    conn: psycopg.Connection,
    *,
    model: str,
    prompt_version: str = PROMPT_VERSION,
) -> dict[tuple[str, date], float]:
    """Return the tagged fraction of 1-3 star reviews per product and month."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.parent_asin, r.review_month,
                   COUNT(t.review_id)::float / COUNT(*) AS coverage
            FROM reviews r
            LEFT JOIN review_tags t
              ON t.review_id = r.review_id
             AND t.prompt_version = %s
             AND t.model = %s
            WHERE r.rating <= %s
            GROUP BY r.parent_asin, r.review_month
            """,
            (prompt_version, model, TAGGING_MAX_RATING),
        )
        return {
            (row["parent_asin"], row["review_month"]): float(row["coverage"])
            for row in cur.fetchall()
        }


def run_detection(
    conn: psycopg.Connection,
    *,
    config: DetectionConfig,
    model: str,
    prompt_version: str = PROMPT_VERSION,
    as_of_month: date | None = None,
    target_month: date | None = None,
    products: set[str] | None = None,
) -> tuple[DetectionSummary, list[AlertCandidate]]:
    """Compute monthly metrics, evaluate alerts, and persist both idempotently.

    Set products to update only those products.
    """
    totals, counts = load_counts_from_db(
        conn,
        model=model,
        prompt_version=prompt_version,
        as_of_month=as_of_month,
    )
    metrics = compute_monthly_metrics(
        totals_by_product_month=totals,
        counts_by_key=counts,
        baseline_months=config.baseline_months,
        coverage_by_product_month=load_tag_coverage(
            conn, model=model, prompt_version=prompt_version
        ),
        min_tag_coverage=config.min_tag_coverage,
    )
    if products is not None:
        metrics = [m for m in metrics if m.parent_asin in products]
    alerts = evaluate_alerts(metrics, config, target_month=target_month)

    summary = DetectionSummary(
        metrics_computed=len(metrics),
        alerts_triggered=len(alerts),
        metrics_incomplete_baseline=sum(not m.baseline_complete for m in metrics),
    )

    with conn.cursor() as cur:
        for m in metrics:
            cur.execute(
                """
                INSERT INTO monthly_metrics (
                    parent_asin, period_month, complaint_type, prompt_version, model,
                    total_reviews, tagged_reviews, complaint_count, complaint_share,
                    baseline_months, baseline_avg_count, baseline_avg_share,
                    relative_rise, share_delta, baseline_complete
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (parent_asin, period_month, complaint_type, prompt_version, model)
                DO UPDATE SET
                    total_reviews = EXCLUDED.total_reviews,
                    tagged_reviews = EXCLUDED.tagged_reviews,
                    complaint_count = EXCLUDED.complaint_count,
                    complaint_share = EXCLUDED.complaint_share,
                    baseline_months = EXCLUDED.baseline_months,
                    baseline_avg_count = EXCLUDED.baseline_avg_count,
                    baseline_avg_share = EXCLUDED.baseline_avg_share,
                    relative_rise = EXCLUDED.relative_rise,
                    share_delta = EXCLUDED.share_delta,
                    baseline_complete = EXCLUDED.baseline_complete,
                    computed_at = NOW()
                """,
                (
                    m.parent_asin,
                    m.period_month,
                    m.complaint_type,
                    prompt_version,
                    model,
                    m.total_reviews,
                    m.tagged_reviews,
                    m.complaint_count,
                    m.complaint_share,
                    m.baseline_months,
                    m.baseline_avg_count,
                    m.baseline_avg_share,
                    m.relative_rise,
                    m.share_delta,
                    m.baseline_complete,
                ),
            )
            summary.metrics_upserted += 1

        for a in alerts:
            cur.execute(
                """
                INSERT INTO alerts (
                    parent_asin, complaint_type, period_month, rule_version,
                    alert_severity, complaint_count, total_reviews, complaint_share,
                    baseline_avg_count, baseline_avg_share, relative_rise, share_delta,
                    thresholds_json, p_value
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (parent_asin, complaint_type, period_month, rule_version)
                DO UPDATE SET
                    alert_severity = EXCLUDED.alert_severity,
                    complaint_count = EXCLUDED.complaint_count,
                    total_reviews = EXCLUDED.total_reviews,
                    complaint_share = EXCLUDED.complaint_share,
                    baseline_avg_count = EXCLUDED.baseline_avg_count,
                    baseline_avg_share = EXCLUDED.baseline_avg_share,
                    relative_rise = EXCLUDED.relative_rise,
                    share_delta = EXCLUDED.share_delta,
                    p_value = EXCLUDED.p_value
                WHERE alerts.complaint_count <> EXCLUDED.complaint_count
                   OR alerts.p_value IS DISTINCT FROM EXCLUDED.p_value
                RETURNING (xmax = 0) AS inserted
                """,
                (
                    a.parent_asin,
                    a.complaint_type,
                    a.period_month,
                    a.rule_version,
                    a.alert_severity,
                    a.complaint_count,
                    a.total_reviews,
                    a.complaint_share,
                    a.baseline_avg_count,
                    a.baseline_avg_share,
                    a.relative_rise,
                    a.share_delta,
                    Jsonb(a.thresholds),
                    a.p_value,
                ),
            )
            row = cur.fetchone()
            if row and row["inserted"]:
                summary.alerts_inserted += 1
            else:
                summary.alerts_deduplicated += 1

    conn.commit()
    return summary, alerts
