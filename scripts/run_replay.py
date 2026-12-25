"""CLI: Run Phase 9 historical month-by-month replay (direct or via APScheduler)."""

from __future__ import annotations

import argparse
import time
from datetime import date

from cva.automation.replay import (
    ReplayMonthResult,
    create_replay_scheduler,
    iter_months,
    replay_month,
)
from cva.config import get_settings
from cva.db import apply_schema, get_conn
from cva.detection.engine import DetectionConfig


def _print_result(r: ReplayMonthResult) -> None:
    print(
        f"  [{r.period_month.isoformat()}] metrics={r.metrics_upserted} "
        f"alerts_new={r.alerts_inserted} alerts_dedup={r.alerts_deduplicated} "
        f"briefs_new={r.briefs_created} briefs_dedup={r.briefs_deduplicated}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical month-by-month replay automation.")
    parser.add_argument("--start-month", type=str, default="2023-07-01")
    parser.add_argument("--end-month", type=str, default="2023-09-01")
    parser.add_argument("--scheduled", action="store_true", help="Drive replay via APScheduler")
    parser.add_argument("--interval-seconds", type=int, default=1)
    args = parser.parse_args()

    settings = get_settings()
    months = iter_months(date.fromisoformat(args.start_month), date.fromisoformat(args.end_month))
    print(f"Historical replay (data ends Sep 2023): {len(months)} months ({months[0]} -> {months[-1]})")

    with get_conn(settings) as conn:
        apply_schema(conn)

    if args.scheduled:
        done: list[ReplayMonthResult] = []

        def _collect(r: ReplayMonthResult) -> None:
            _print_result(r)
            done.append(r)

        scheduler = create_replay_scheduler(
            settings,
            months,
            interval_seconds=args.interval_seconds,
            on_result=_collect,
        )
        scheduler.start()
        while len(done) < len(months):
            time.sleep(0.25)
        if scheduler.running:
            scheduler.shutdown(wait=False)
    else:
        cfg = DetectionConfig.from_settings(settings)
        with get_conn(settings) as conn:
            for m in months:
                res = replay_month(conn, period_month=m, config=cfg, model=settings.llm_model)
                _print_result(res)


if __name__ == "__main__":
    main()
