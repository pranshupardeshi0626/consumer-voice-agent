"""CLI: Create a blank 200-review random sample CSV for unbiased human labeling."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from cva.config import get_settings
from cva.db import get_conn
from cva.eval.sampling import sample_reviews_from_db, write_blank_labeling_csv


def _parse_date(val: str | None) -> date | None:
    return date.fromisoformat(val) if val else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Create blank CSV of randomly sampled reviews for hand labeling.")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-date", type=str, default=None, help="Optional review_month >= YYYY-MM-DD")
    parser.add_argument("--max-date", type=str, default=None, help="Optional review_month <= YYYY-MM-DD")
    parser.add_argument("--max-rating", type=float, default=None, help="Optional rating <= N (e.g. 3.0)")
    parser.add_argument("--out", type=Path, default=Path("data/eval/labeling_sample.csv"))
    args = parser.parse_args()

    settings = get_settings().as_role("worker")
    with get_conn(settings) as conn:
        rows = sample_reviews_from_db(
            conn,
            sample_size=args.sample_size,
            seed=args.seed,
            min_date=_parse_date(args.min_date),
            max_date=_parse_date(args.max_date),
            max_rating=args.max_rating,
        )

    stats = write_blank_labeling_csv(rows, args.out, seed=args.seed)
    print("=== EVAL SAMPLE CREATED (HUMAN LABELS BLANK) ===")
    print(f"Output path     : {stats.output_path}")
    print(f"Rows written    : {stats.row_count}")
    print(f"Seed            : {stats.seed}")
    print(f"Unique products : {stats.unique_products}")
    print(f"Rating counts   : {stats.rating_counts}")
    print("Note: human_complaint_type, human_severity, human_notes are intentionally BLANK.")


if __name__ == "__main__":
    main()
