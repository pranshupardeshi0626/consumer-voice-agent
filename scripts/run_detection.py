"""CLI entrypoint for Phase 4 deterministic detection (no LLM)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date

from cva.config import get_settings
from cva.db import get_conn
from cva.detection.engine import DetectionConfig, run_detection
from cva.tagging.pipeline import PROMPT_VERSION


def _parse_date(val: str | None) -> date | None:
    return date.fromisoformat(val) if val else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure-code monthly complaint detection.")
    parser.add_argument("--min-count", type=int, default=None)
    parser.add_argument("--min-rise", type=float, default=None)
    parser.add_argument("--min-share-delta", type=float, default=None)
    parser.add_argument("--baseline-months", type=int, default=None)
    parser.add_argument("--target-month", type=str, default=None, help="Optional YYYY-MM-01")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--prompt-version", type=str, default=PROMPT_VERSION)
    args = parser.parse_args()

    settings = get_settings().as_role("worker")
    base = DetectionConfig.from_settings(settings)
    cfg = replace(
        base,
        min_count=args.min_count if args.min_count is not None else base.min_count,
        min_relative_rise=args.min_rise if args.min_rise is not None else base.min_relative_rise,
        min_share_delta=args.min_share_delta if args.min_share_delta is not None else base.min_share_delta,
        baseline_months=args.baseline_months if args.baseline_months is not None else base.baseline_months,
    )
    model = args.model or settings.llm_model
    target_month = _parse_date(args.target_month)

    with get_conn(settings) as conn:
        summary, alerts = run_detection(
            conn,
            config=cfg,
            model=model,
            prompt_version=args.prompt_version,
            as_of_month=target_month,
            target_month=target_month,
        )

    print("=== DETECTION SUMMARY (PURE CODE, NO LLM) ===")
    print(f"Model / prompt_version : {model} / {args.prompt_version}")
    print(f"Thresholds             : {cfg.to_dict()}")
    print(f"Metrics upserted       : {summary.metrics_upserted}")
    print(f"Incomplete baselines   : {summary.metrics_incomplete_baseline}")
    print(f"Alerts triggered       : {summary.alerts_triggered}")
    print(f"Alerts newly inserted  : {summary.alerts_inserted}")
    print(f"Alerts deduplicated    : {summary.alerts_deduplicated}")

    if alerts:
        print("\n=== RAISED ALERTS ===")
        print(f"{'month':<10} {'asin':<11} {'type':<20} {'sev':<9} {'cnt':>4} {'tot':>4} {'share':>6} {'base':>5} {'rise':>6}")
        for a in alerts:
            rise_s = f"{a.relative_rise:.2f}" if a.relative_rise is not None else "  new"
            print(
                f"{a.period_month.isoformat():<10} {a.parent_asin:<11} {a.complaint_type:<20} "
                f"{a.alert_severity:<9} {a.complaint_count:>4} {a.total_reviews:>4} "
                f"{a.complaint_share:>6.2%} {a.baseline_avg_count:>5.2f} {rise_s:>6}"
            )


if __name__ == "__main__":
    main()
