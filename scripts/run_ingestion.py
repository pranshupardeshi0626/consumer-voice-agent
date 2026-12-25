"""CLI entrypoint for Phase 1 streaming ingestion."""

from __future__ import annotations

import argparse

from cva.config import get_settings
from cva.ingestion.pipeline import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 streaming ingestion.")
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=None,
        help="Optional cap on scanned review lines (for debugging only).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stream, select, clean, and print summary without writing to PostgreSQL.",
    )
    args = parser.parse_args()

    settings = get_settings()
    summary, products, _ = run_ingestion(
        settings,
        max_reviews=args.max_reviews,
        dry_run=args.dry_run,
    )

    print("\n=== INGESTION SUMMARY ===")
    print(f"Metadata rows scanned : {summary.meta_rows_scanned:,}")
    print(f"Reviews scanned       : {summary.reviews_scanned:,}")
    print(f"Dataset date range    : {summary.dataset_min_at} -> {summary.dataset_max_at}")
    print(f"Reviews skipped       : {summary.reviews_skipped:,}")
    print(f"Duplicates dropped    : {summary.duplicates_dropped:,}")
    print(f"Products loaded       : {summary.products_loaded}")
    print(f"Reviews loaded        : {summary.reviews_loaded:,}")
    print(f"Elapsed               : {summary.elapsed_seconds:.1f}s")
    print(f"Dry run               : {args.dry_run}")

    print("\n=== SELECTED PRODUCTS ===")
    print(f"{'#':>2}  {'parent_asin':<11}  {'revs':>6}  {'months':>6}  {'UPC':<3}  {'brand':<20}  title")
    for idx, p in enumerate(products, start=1):
        upc_flag = "yes" if p.upc else "no"
        brand = (p.brand or "-")[:20]
        title = p.title[:55]
        print(
            f"{idx:>2}  {p.parent_asin:<11}  {p.selected_reviews:>6}  {p.active_months:>6}  "
            f"{upc_flag:<3}  {brand:<20}  {title}"
        )


if __name__ == "__main__":
    main()
