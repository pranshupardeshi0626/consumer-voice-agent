"""Precision, recall, F1, confusion matrix, and quote-verification metrics against human labels."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from cva.tagging.schemas import COMPLAINT_TYPES, SEVERITIES


@dataclass(frozen=True)
class ClassMetrics:
    label: str
    support: int
    predicted: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass
class EvaluationReport:
    csv_rows: int = 0
    labeled_rows: int = 0
    scored_rows: int = 0
    unlabeled_rows: int = 0
    invalid_label_rows: int = 0
    missing_prediction_rows: int = 0
    accuracy: float | None = None
    severity_exact_match: float | None = None
    quote_verified_rate: float | None = None
    macro_precision: float | None = None
    macro_recall: float | None = None
    macro_f1: float | None = None
    per_class: list[ClassMetrics] = field(default_factory=list)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)


def _safe_div(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def load_human_labels(csv_path: Path) -> tuple[dict[int, tuple[str, str]], int, int, int]:
    """Load non-empty human labels from CSV.

    Returns:
        (labels_by_review_id, total_rows, unlabeled_rows, invalid_rows)
    """
    labels: dict[int, tuple[str, str]] = {}
    total = 0
    unlabeled = 0
    invalid = 0

    valid_types = set(COMPLAINT_TYPES)
    valid_sev = set(SEVERITIES)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            ctype = (row.get("human_complaint_type") or "").strip().lower()
            sev = (row.get("human_severity") or "").strip().lower()
            if not ctype:
                unlabeled += 1
                continue
            if ctype not in valid_types:
                invalid += 1
                continue
            if sev and sev not in valid_sev:
                invalid += 1
                continue
            labels[int(row["review_id"])] = (ctype, sev)

    return labels, total, unlabeled, invalid


def compute_metrics(
    pairs: list[tuple[str, str, str, str, bool]],
    *,
    csv_rows: int = 0,
    labeled_rows: int = 0,
    unlabeled_rows: int = 0,
    invalid_label_rows: int = 0,
    missing_prediction_rows: int = 0,
) -> EvaluationReport:
    """Compute per-class P/R/F1 from (human_type, pred_type, human_sev, pred_sev, quote_verified)."""
    report = EvaluationReport(
        csv_rows=csv_rows,
        labeled_rows=labeled_rows,
        scored_rows=len(pairs),
        unlabeled_rows=unlabeled_rows,
        invalid_label_rows=invalid_label_rows,
        missing_prediction_rows=missing_prediction_rows,
    )
    if not pairs:
        return report

    confusion: dict[str, dict[str, int]] = {
        true_l: dict.fromkeys(COMPLAINT_TYPES, 0) for true_l in COMPLAINT_TYPES
    }
    exact_type = 0
    sev_compared = 0
    sev_match = 0
    quotes_checked = 0
    quotes_ok = 0

    for h_type, p_type, h_sev, p_sev, q_verified in pairs:
        confusion[h_type][p_type] += 1
        if h_type == p_type:
            exact_type += 1
        if h_sev:
            sev_compared += 1
            if h_sev == p_sev:
                sev_match += 1
        if p_type != "no_complaint":
            quotes_checked += 1
            if q_verified:
                quotes_ok += 1

    per_class: list[ClassMetrics] = []
    p_vals: list[float] = []
    r_vals: list[float] = []
    f_vals: list[float] = []

    for label in COMPLAINT_TYPES:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in COMPLAINT_TYPES if other != label)
        fn = sum(confusion[label][other] for other in COMPLAINT_TYPES if other != label)
        support = tp + fn
        predicted = tp + fp
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = (
            round(2 * prec * rec / (prec + rec), 4)
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else (0.0 if (prec is not None and rec is not None) else None)
        )
        per_class.append(
            ClassMetrics(
                label=label,
                support=support,
                predicted=predicted,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=prec,
                recall=rec,
                f1=f1,
            )
        )
        if support > 0 and prec is not None:
            p_vals.append(prec)
        if support > 0 and rec is not None:
            r_vals.append(rec)
        if support > 0 and f1 is not None:
            f_vals.append(f1)

    report.accuracy = _safe_div(exact_type, len(pairs))
    report.severity_exact_match = _safe_div(sev_match, sev_compared)
    report.quote_verified_rate = _safe_div(quotes_ok, quotes_checked)
    report.macro_precision = round(sum(p_vals) / len(p_vals), 4) if p_vals else None
    report.macro_recall = round(sum(r_vals) / len(r_vals), 4) if r_vals else None
    report.macro_f1 = round(sum(f_vals) / len(f_vals), 4) if f_vals else None
    report.per_class = per_class
    report.confusion = confusion
    return report
