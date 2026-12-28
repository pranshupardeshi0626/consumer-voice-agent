"""Unit tests for Phase 4 pure-code monthly complaint detection and alert rules."""

from __future__ import annotations

from datetime import date

import pytest

from cva.detection.engine import (
    DetectionConfig,
    compute_monthly_metrics,
    evaluate_alerts,
    fisher_p_value,
    shift_month,
)


def test_shift_month_handles_year_boundaries() -> None:
    assert shift_month(date(2023, 1, 1), -1) == date(2022, 12, 1)
    assert shift_month(date(2023, 1, 1), -3) == date(2022, 10, 1)
    assert shift_month(date(2022, 11, 1), 3) == date(2023, 2, 1)


def test_compute_monthly_metrics_treats_missing_calendar_months_as_zero() -> None:
    # Product P1 has complaints ONLY in Jan 2023 (count=6) and Oct 2022 (count=3).
    # Trailing 3 calendar months for Jan 2023 are Dec 2022 (0), Nov 2022 (0), Oct 2022 (3).
    # True baseline_avg_count MUST be (0 + 0 + 3) / 3 = 1.0 (NOT 3.0!).
    totals = {
        ("P1", date(2022, 10, 1)): (30, 10),
        ("P1", date(2022, 11, 1)): (30, 10),
        ("P1", date(2022, 12, 1)): (30, 10),
        ("P1", date(2023, 1, 1)): (30, 10),
    }
    counts = {
        ("P1", date(2022, 10, 1), "expired_stale"): 3,
        ("P1", date(2023, 1, 1), "expired_stale"): 6,
    }
    rows = compute_monthly_metrics(
        totals_by_product_month=totals,
        counts_by_key=counts,
        baseline_months=3,
    )
    jan = next(r for r in rows if r.period_month == date(2023, 1, 1))
    assert jan.baseline_avg_count == 1.0
    assert jan.complaint_share == 0.2
    assert jan.relative_rise == 5.0  # (6 - 1) / 1
    assert abs(jan.share_delta - (0.2 - (0.1 / 3))) < 1e-4


def test_evaluate_alerts_enforces_min_count_rise_and_share_delta() -> None:
    totals = {
        ("P1", date(2022, 10, 1)): (100, 20),
        ("P1", date(2022, 11, 1)): (100, 20),
        ("P1", date(2022, 12, 1)): (100, 20),
        ("P1", date(2023, 1, 1)): (100, 20),
        ("P2", date(2023, 1, 1)): (10, 5),
        ("P3", date(2022, 10, 1)): (1000, 200),
        ("P3", date(2022, 11, 1)): (1000, 200),
        ("P3", date(2022, 12, 1)): (1000, 200),
        ("P3", date(2023, 1, 1)): (1000, 200),
    }
    counts = {
        # P1: spikes 2->8 (+300%, share 2%->8%, delta +6pp) => SHOULD ALERT
        ("P1", date(2022, 10, 1), "packaging_damage"): 2,
        ("P1", date(2022, 11, 1), "packaging_damage"): 2,
        ("P1", date(2022, 12, 1), "packaging_damage"): 2,
        ("P1", date(2023, 1, 1), "packaging_damage"): 8,
        # P2: 0->3 (share 30%) but count 3 < min_count 5 => MUST NOT ALERT
        ("P2", date(2023, 1, 1), "expired_stale"): 3,
        # P3: spikes 2->6 (+200%) but share 0.2%->0.6% (delta +0.4pp < 5pp) => MUST NOT ALERT
        ("P3", date(2022, 10, 1), "quality_taste"): 2,
        ("P3", date(2022, 11, 1), "quality_taste"): 2,
        ("P3", date(2022, 12, 1), "quality_taste"): 2,
        ("P3", date(2023, 1, 1), "quality_taste"): 6,
    }
    metrics = compute_monthly_metrics(
        totals_by_product_month=totals,
        counts_by_key=counts,
        baseline_months=3,
    )
    cfg = DetectionConfig(min_count=5, min_relative_rise=0.50, min_share_delta=0.05, baseline_months=3)
    alerts = evaluate_alerts(metrics, cfg, target_month=date(2023, 1, 1))
    assert len(alerts) == 1
    assert alerts[0].parent_asin == "P1"
    assert alerts[0].complaint_type == "packaging_damage"
    assert alerts[0].alert_severity == "high"


def test_safety_illness_cluster_is_critical() -> None:
    totals = {("P_SAFE", date(2023, 3, 1)): (20, 10)}
    counts = {("P_SAFE", date(2023, 3, 1), "safety_illness"): 5}
    metrics = compute_monthly_metrics(
        totals_by_product_month=totals,
        counts_by_key=counts,
        baseline_months=3,
    )
    cfg = DetectionConfig(min_count=5, min_relative_rise=0.50, min_share_delta=0.05, baseline_months=3)
    alerts = evaluate_alerts(metrics, cfg)
    assert len(alerts) == 1
    assert alerts[0].alert_severity == "critical"
    assert alerts[0].relative_rise is None  # baseline was 0 (new-onset spike)


def _spike(coverage: dict[tuple[str, date], float]) -> list:
    totals = {("P1", date(2022, m, 1)): (100, 0) for m in (10, 11, 12)}
    totals[("P1", date(2023, 1, 1))] = (100, 20)
    metrics = compute_monthly_metrics(
        totals_by_product_month=totals,
        counts_by_key={("P1", date(2023, 1, 1), "expired_stale"): 12},
        coverage_by_product_month=coverage,
    )
    return evaluate_alerts(metrics, DetectionConfig())


def test_under_tagged_months_never_produce_a_spike() -> None:
    full = {("P1", date(2022, m, 1)): 1.0 for m in (10, 11, 12)} | {("P1", date(2023, 1, 1)): 1.0}
    assert len(_spike(full)) == 1
    # One sparse baseline month, or a sparse current month, makes the comparison meaningless
    assert _spike(full | {("P1", date(2022, 10, 1)): 0.07}) == []
    assert _spike(full | {("P1", date(2023, 1, 1)): 0.5}) == []


def test_single_safety_report_alerts_even_without_a_baseline() -> None:
    metrics = compute_monthly_metrics(
        totals_by_product_month={("P1", date(2023, 3, 1)): (500, 3)},
        counts_by_key={("P1", date(2023, 3, 1), "safety_illness"): 1},
        coverage_by_product_month={("P1", date(2023, 2, 1)): 0.0},
    )
    alerts = evaluate_alerts(metrics, DetectionConfig())
    assert [a.alert_severity for a in alerts] == ["high"]


def test_exact_test_separates_real_spikes_from_small_number_noise() -> None:
    # Expected values from scipy.stats.fisher_exact(..., alternative="greater")
    assert fisher_p_value(21, 128, 21, 374) == pytest.approx(0.000308, abs=1e-6)
    assert fisher_p_value(15, 54, 25, 104) == pytest.approx(0.371, abs=1e-3)
    assert fisher_p_value(5, 5, 0, 0) == 1.0  # Nothing to compare with
    spike = _spike({("P1", date(y, m, 1)): 1.0 for y, m in ((2022, 10), (2022, 11), (2022, 12), (2023, 1))})
    assert spike[0].p_value < 0.001


def test_safety_reports_are_not_judged_by_the_exact_test() -> None:
    metrics = compute_monthly_metrics(
        totals_by_product_month={("P1", date(2023, 3, 1)): (500, 3)},
        counts_by_key={("P1", date(2023, 3, 1), "safety_illness"): 1},
    )
    assert evaluate_alerts(metrics, DetectionConfig())[0].p_value is None
