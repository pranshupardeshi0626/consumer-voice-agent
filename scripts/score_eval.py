"""CLI: Score LLM review_tags against a hand-labeled CSV (reports precision & recall per class)."""

from __future__ import annotations

import argparse
from pathlib import Path

from cva.config import get_settings
from cva.db import get_conn
from cva.eval.baseline import classify_keyword_baseline
from cva.eval.metrics import compute_metrics, load_human_labels
from cva.tagging.pipeline import PROMPT_VERSION


def _fmt(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "  n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score review_tags against hand-labeled eval CSV.")
    parser.add_argument("--csv", type=Path, default=Path("data/eval/labeling_sample.csv"))
    parser.add_argument("--model", type=str, default=None, help="Defaults to LLM_MODEL from .env")
    parser.add_argument("--prompt-version", type=str, default=PROMPT_VERSION)
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Labeled CSV not found: {args.csv}")

    human_labels, total_rows, unlabeled_rows, invalid_rows = load_human_labels(args.csv)
    settings = get_settings().as_role("worker")
    model = args.model or settings.llm_model

    print(f"Loaded CSV      : {args.csv}")
    print(f"Rows in CSV     : {total_rows} (labeled={len(human_labels)}, blank={unlabeled_rows}, invalid={invalid_rows})")
    print(f"Evaluating model: {model} (prompt_version={args.prompt_version})")

    if not human_labels:
        print("\nNo human labels found yet. Fill in human_complaint_type (and optionally human_severity) first.")
        return

    review_ids = list(human_labels.keys())
    with get_conn(settings) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT review_id, complaint_type, severity, quote_verified
            FROM review_tags
            WHERE prompt_version = %s
              AND model = %s
              AND review_id = ANY(%s)
            """,
            (args.prompt_version, model, review_ids),
        )
        preds = {int(r["review_id"]): r for r in cur.fetchall()}

    pairs: list[tuple[str, str, str, str, bool]] = []
    missing_preds = 0
    for rid, (h_type, h_sev) in human_labels.items():
        p = preds.get(rid)
        if p is None:
            missing_preds += 1
            continue
        pairs.append(
            (h_type, str(p["complaint_type"]), h_sev, str(p["severity"]), bool(p["quote_verified"]))
        )

    report = compute_metrics(
        pairs,
        csv_rows=total_rows,
        labeled_rows=len(human_labels),
        unlabeled_rows=unlabeled_rows,
        invalid_label_rows=invalid_rows,
        missing_prediction_rows=missing_preds,
    )

    print(f"\nScored rows     : {report.scored_rows} (missing LLM tag for {report.missing_prediction_rows} labeled rows)")
    if report.scored_rows == 0:
        print("Tag the labeled review_ids first (scripts/run_tagging.py) before computing precision/recall.")
        return

    print(f"Overall accuracy: {_fmt(report.accuracy)}")
    print(f"Severity match  : {_fmt(report.severity_exact_match)}")
    print(f"Quote verified  : {_fmt(report.quote_verified_rate)}")
    print(f"Macro P / R / F1: {_fmt(report.macro_precision)} / {_fmt(report.macro_recall)} / {_fmt(report.macro_f1)}")

    print("\n=== PER-CLASS METRICS (LLM) ===")
    print(f"{'complaint_type':<20} {'supp':>5} {'pred':>5} {'tp':>4} {'fp':>4} {'fn':>4} {'prec':>6} {'rec':>6} {'f1':>6}")
    for m in report.per_class:
        print(
            f"{m.label:<20} {m.support:>5} {m.predicted:>5} {m.tp:>4} {m.fp:>4} {m.fn:>4} "
            f"{_fmt(m.precision):>6} {_fmt(m.recall):>6} {_fmt(m.f1):>6}"
        )

    # Side-by-side simple keyword baseline on the exact same scored reviews
    with get_conn(settings) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT review_id, title, text FROM reviews WHERE review_id = ANY(%s)",
            (list(preds.keys()),),
        )
        rev_texts = {int(r["review_id"]): (r["title"] or "", r["text"] or "") for r in cur.fetchall()}

    base_pairs: list[tuple[str, str, str, str, bool]] = []
    for rid, (h_type, h_sev) in human_labels.items():
        if rid not in preds or rid not in rev_texts:
            continue
        t, x = rev_texts[rid]
        base_pred = classify_keyword_baseline(t, x)
        base_pairs.append((h_type, base_pred, h_sev, "", True))

    base_report = compute_metrics(base_pairs, csv_rows=total_rows, labeled_rows=len(human_labels))
    print("\n=== LLM VS KEYWORD BASELINE (SAME SCORED REVIEWS) ===")
    print(f"{'Model':<26} {'Acc':>6} {'Macro-P':>8} {'Macro-R':>8} {'Macro-F1':>9}")
    print(
        f"{model:<26} {_fmt(report.accuracy):>6} {_fmt(report.macro_precision):>8} "
        f"{_fmt(report.macro_recall):>8} {_fmt(report.macro_f1):>9}"
    )
    print(
        f"{'keyword_regex_baseline':<26} {_fmt(base_report.accuracy):>6} {_fmt(base_report.macro_precision):>8} "
        f"{_fmt(base_report.macro_recall):>8} {_fmt(base_report.macro_f1):>9}"
    )


if __name__ == "__main__":
    main()
