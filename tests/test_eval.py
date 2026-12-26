"""Unit tests for Phase 3 sampling safety and precision/recall/F1 evaluation metrics."""

from __future__ import annotations

import csv
from pathlib import Path

from cva.eval.baseline import classify_keyword_baseline
from cva.eval.metrics import compute_metrics, load_human_labels
from cva.eval.sampling import LABELING_COLUMNS, write_blank_labeling_csv


def test_write_blank_labeling_csv_leaves_labels_empty_and_omits_user_id(tmp_path: Path) -> None:
    out = tmp_path / "sample.csv"
    rows = [
        {
            "review_id": 1,
            "parent_asin": "P1",
            "product_title": "Test Tea",
            "review_month": "2023-01-01",
            "rating": 2.0,
            "title": "Stale",
            "text": "Tasted stale.",
            "user_id": "SHOULD_NOT_APPEAR",
            "complaint_type": "expired_stale",  # LLM prediction must NOT leak
        }
    ]
    stats = write_blank_labeling_csv(rows, out, seed=42)
    assert stats.row_count == 1
    assert stats.unique_products == 1

    with out.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == LABELING_COLUMNS
        read_rows = list(reader)

    assert len(read_rows) == 1
    assert read_rows[0]["human_complaint_type"] == ""
    assert read_rows[0]["human_severity"] == ""
    assert read_rows[0]["human_notes"] == ""
    raw_csv = out.read_text(encoding="utf-8")
    assert "SHOULD_NOT_APPEAR" not in raw_csv
    assert "expired_stale" not in raw_csv


def test_load_human_labels_skips_blank_and_counts_invalid(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(LABELING_COLUMNS))
        w.writeheader()
        w.writerow({"review_id": 1, "human_complaint_type": "expired_stale", "human_severity": "high"})
        w.writerow({"review_id": 2, "human_complaint_type": "", "human_severity": ""})
        w.writerow({"review_id": 3, "human_complaint_type": "bogus_label", "human_severity": "low"})
        w.writerow({"review_id": 4, "human_complaint_type": "no_complaint", "human_severity": "none"})

    labels, total, unlabeled, invalid = load_human_labels(path)
    assert total == 4
    assert unlabeled == 1
    assert invalid == 1
    assert labels == {1: ("expired_stale", "high"), 4: ("no_complaint", "none")}


def test_compute_metrics_precision_recall_f1_and_zero_support() -> None:
    # (human_type, pred_type, human_sev, pred_sev, quote_verified)
    pairs = [
        ("expired_stale", "expired_stale", "high", "high", True),
        ("expired_stale", "quality_taste", "medium", "medium", False),
        ("packaging_damage", "expired_stale", "high", "high", True),
        ("packaging_damage", "packaging_damage", "high", "medium", True),
        ("no_complaint", "no_complaint", "none", "none", True),
    ]
    report = compute_metrics(pairs, csv_rows=5, labeled_rows=5)
    by_label = {m.label: m for m in report.per_class}

    # expired_stale: tp=1, fp=1, fn=1 -> P=0.5, R=0.5, F1=0.5
    exp = by_label["expired_stale"]
    assert exp.tp == 1 and exp.fp == 1 and exp.fn == 1
    assert exp.precision == 0.5 and exp.recall == 0.5 and exp.f1 == 0.5

    # packaging_damage: tp=1, fp=0, fn=1 -> P=1.0, R=0.5, F1=0.6667
    pkg = by_label["packaging_damage"]
    assert pkg.precision == 1.0 and pkg.recall == 0.5 and pkg.f1 == 0.6667

    # quality_taste: tp=0, fp=1, fn=0 -> P=0.0, R=None (0 support)
    qt = by_label["quality_taste"]
    assert qt.precision == 0.0 and qt.recall is None and qt.support == 0

    assert report.accuracy == 0.6
    assert report.severity_exact_match == 0.8
    assert report.quote_verified_rate == 0.75  # 3/4 complaint predictions had verified quotes


def test_compute_metrics_handles_empty_pairs() -> None:
    report = compute_metrics([], csv_rows=200, labeled_rows=0, unlabeled_rows=200)
    assert report.scored_rows == 0
    assert report.accuracy is None
    assert report.macro_precision is None
    assert report.per_class == []


def test_keyword_baseline_prioritizes_safety_and_handles_no_complaint() -> None:
    assert classify_keyword_baseline("Terrible", "Box was crushed and I found mold inside") == "safety_illness"
    assert classify_keyword_baseline("Old", "Expired two months ago") == "expired_stale"
    assert classify_keyword_baseline("Broken jar", "Lid arrived unsealed and leaking") == "packaging_damage"
    assert classify_keyword_baseline("Missing", "Wrong flavor and only received half") == "wrong_missing_item"
    assert classify_keyword_baseline("Too bitter", "Awful taste compared to before") == "quality_taste"
    assert classify_keyword_baseline("Pricey", "Expensive and late delivery") == "other_complaint"
    assert classify_keyword_baseline("Great!", "My family enjoys this every morning.") == "no_complaint"
