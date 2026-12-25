"""Reproducible random sampling for unbiased human labeling (never writes LLM labels or user_id)."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import psycopg

LABELING_COLUMNS: tuple[str, ...] = (
    "review_id",
    "parent_asin",
    "product_title",
    "review_month",
    "rating",
    "title",
    "text",
    "human_complaint_type",
    "human_severity",
    "human_notes",
)


@dataclass(frozen=True)
class SampleStats:
    output_path: Path
    row_count: int
    seed: int
    rating_counts: dict[float, int]
    unique_products: int


def sample_reviews_from_db(
    conn: psycopg.Connection,
    *,
    sample_size: int = 200,
    seed: int = 42,
    min_date: date | None = None,
    max_date: date | None = None,
    max_rating: float | None = None,
) -> list[dict[str, Any]]:
    """Fetch matching real reviews deterministically and draw a reproducible random sample."""
    clauses = ["TRUE"]
    params: list[Any] = []
    if min_date is not None:
        clauses.append("r.review_month >= %s")
        params.append(min_date)
    if max_date is not None:
        clauses.append("r.review_month <= %s")
        params.append(max_date)
    if max_rating is not None:
        clauses.append("r.rating <= %s")
        params.append(max_rating)

    sql = f"""
        SELECT r.review_id, r.parent_asin, p.title AS product_title,
               r.review_month, r.rating, r.title, r.text
        FROM reviews r
        JOIN products p ON p.parent_asin = r.parent_asin
        WHERE {" AND ".join(clauses)}
        ORDER BY r.review_id ASC
    """
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = list(cur.fetchall())

    rng = random.Random(seed)
    if sample_size >= len(rows):
        chosen = rows
    else:
        chosen = rng.sample(rows, sample_size)
    chosen.sort(key=lambda r: r["review_id"])
    return chosen


def write_blank_labeling_csv(
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    seed: int = 42,
) -> SampleStats:
    """Write reviews to CSV with EMPTY human label columns (no LLM predictions, no user_id)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rating_counts: dict[float, int] = {}
    products: set[str] = set()

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(LABELING_COLUMNS))
        writer.writeheader()
        for row in rows:
            rating = float(row["rating"])
            rating_counts[rating] = rating_counts.get(rating, 0) + 1
            products.add(str(row["parent_asin"]))
            writer.writerow(
                {
                    "review_id": row["review_id"],
                    "parent_asin": row["parent_asin"],
                    "product_title": row["product_title"],
                    "review_month": row["review_month"],
                    "rating": rating,
                    "title": row["title"],
                    "text": row["text"],
                    # Intentionally left BLANK for human labeling
                    "human_complaint_type": "",
                    "human_severity": "",
                    "human_notes": "",
                }
            )

    return SampleStats(
        output_path=output_path,
        row_count=len(rows),
        seed=seed,
        rating_counts=dict(sorted(rating_counts.items())),
        unique_products=len(products),
    )
