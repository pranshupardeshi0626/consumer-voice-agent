"""Two-pass streaming ingestion pipeline for Amazon Reviews 2023 (Grocery & Gourmet Food).

Pass 1: Stream metadata (keeping only tiny eligibility hints) and stream reviews to compute
        per-parent_asin counts, negative (1-2 star) counts, and active-month bitmasks.
Selection: Choose 30 diverse grocery products with high volume spread across many months.
Pass 2: Stream metadata for selected products and stream reviews matching those 30
        parent_asins, clean/deduplicate (dropping raw user_id), and upsert into PostgreSQL.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from cva.config import Settings
from cva.db import apply_schema, get_conn
from cva.ingestion.cleaning import (
    clean_text,
    extract_brand,
    is_likely_non_food,
    normalize_product,
    normalize_review,
    normalize_upc,
)
from cva.schemas import ProductRecord, ReviewRecord


@dataclass(slots=True)
class MetaHint:
    parent_asin: str
    brand_key: str
    has_brand: bool
    has_upc: bool
    has_categories: bool
    is_non_food: bool


@dataclass(slots=True)
class ProductStats:
    total_reviews: int = 0
    neg_reviews: int = 0  # rating <= 2.0
    month_mask: int = 0   # bitmask of months since 2000-01

    def record(self, rating: float, dt: datetime) -> None:
        self.total_reviews += 1
        if rating <= 2.0:
            self.neg_reviews += 1
        month_idx = (dt.year - 2000) * 12 + (dt.month - 1)
        if 0 <= month_idx < 512:
            self.month_mask |= 1 << month_idx

    @property
    def active_months(self) -> int:
        return self.month_mask.bit_count()


@dataclass
class SelectedCandidate:
    parent_asin: str
    brand_key: str
    total_reviews: int
    neg_reviews: int
    active_months: int
    has_upc: bool
    score: float


@dataclass
class IngestionSummary:
    meta_rows_scanned: int = 0
    reviews_scanned: int = 0
    reviews_skipped: int = 0
    duplicates_dropped: int = 0
    selected_asins: list[str] = field(default_factory=list)
    products_loaded: int = 0
    reviews_loaded: int = 0
    dataset_min_at: datetime | None = None
    dataset_max_at: datetime | None = None
    elapsed_seconds: float = 0.0


def _open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def scan_metadata_hints(meta_path: Path) -> tuple[dict[str, MetaHint], int]:
    """Stream metadata once and keep only compact hints needed for product selection."""
    hints: dict[str, MetaHint] = {}
    rows = 0
    with _open_jsonl(meta_path) as f:
        for line in f:
            rows += 1
            obj = json.loads(line)
            pa = clean_text(obj.get("parent_asin"))
            if not pa:
                continue
            brand = extract_brand(obj)
            details = obj.get("details") if isinstance(obj.get("details"), dict) else {}
            hints[pa] = MetaHint(
                parent_asin=pa,
                brand_key=(brand or pa).strip().lower(),
                has_brand=brand is not None,
                has_upc=normalize_upc(details.get("UPC")) is not None,
                has_categories=bool(obj.get("categories")),
                is_non_food=is_likely_non_food(obj),
            )
    return hints, rows


def scan_review_stats(
    reviews_path: Path,
    valid_asins: set[str],
    *,
    max_reviews: int | None = None,
    log_every: int = 500_000,
) -> tuple[dict[str, ProductStats], int, datetime | None, datetime | None]:
    """Stream reviews once to accumulate per-product volume, negative count, and active months."""
    stats: dict[str, ProductStats] = {}
    scanned = 0
    min_ts_ms: int | None = None
    max_ts_ms: int | None = None
    t0 = time.monotonic()

    with _open_jsonl(reviews_path) as f:
        for line in f:
            scanned += 1
            obj = json.loads(line)
            pa = obj.get("parent_asin")
            ts = obj.get("timestamp")
            rating = obj.get("rating")
            if isinstance(ts, (int, float)) and ts > 0:
                ts_int = int(ts)
                min_ts_ms = ts_int if min_ts_ms is None else min(min_ts_ms, ts_int)
                max_ts_ms = ts_int if max_ts_ms is None else max(max_ts_ms, ts_int)

            if (
                not pa
                or pa not in valid_asins
                or not isinstance(rating, (int, float))
                or not isinstance(ts, (int, float))
                or ts <= 0
            ):
                if max_reviews and scanned >= max_reviews:
                    break
                continue

            dt = datetime.fromtimestamp(ts / 1000.0, tz=UTC)
            ps = stats.get(pa)
            if ps is None:
                ps = ProductStats()
                stats[pa] = ps
            ps.record(float(rating), dt)

            if log_every and scanned % log_every == 0:
                elapsed = time.monotonic() - t0
                print(
                    f"  [pass 1] scanned {scanned:,} reviews ({len(stats):,} products, {elapsed:.1f}s)",
                    flush=True,
                )

            if max_reviews and scanned >= max_reviews:
                break

    min_dt = datetime.fromtimestamp(min_ts_ms / 1000.0, tz=UTC) if min_ts_ms else None
    max_dt = datetime.fromtimestamp(max_ts_ms / 1000.0, tz=UTC) if max_ts_ms else None
    return stats, scanned, min_dt, max_dt


def select_products(
    hints: dict[str, MetaHint],
    stats: dict[str, ProductStats],
    *,
    target_count: int = 30,
    min_review_months: int = 24,
    min_total_reviews: int = 150,
    min_negative_reviews: int = 15,
    max_per_brand: int = 2,
) -> list[SelectedCandidate]:
    """Select diverse grocery products with strong longevity, volume, and complaint signal."""
    candidates: list[SelectedCandidate] = []
    for pa, ps in stats.items():
        hint = hints.get(pa)
        if hint is None or hint.is_non_food:
            continue
        active_m = ps.active_months
        if active_m < min_review_months:
            continue
        if ps.total_reviews < min_total_reviews:
            continue
        if ps.neg_reviews < min_negative_reviews:
            continue

        # Balanced score: favor many active months, high (log-scaled) volume, complaint signal,
        # and rich metadata (UPC helps precise openFDA recall matching in Phase 5).
        score = (
            active_m * 2.0
            + math.log1p(ps.total_reviews) * 10.0
            + math.log1p(ps.neg_reviews) * 6.0
            + (15.0 if hint.has_upc else 0.0)
            + (8.0 if hint.has_brand else 0.0)
            + (6.0 if hint.has_categories else 0.0)
        )
        candidates.append(
            SelectedCandidate(
                parent_asin=pa,
                brand_key=hint.brand_key,
                total_reviews=ps.total_reviews,
                neg_reviews=ps.neg_reviews,
                active_months=active_m,
                has_upc=hint.has_upc,
                score=score,
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.parent_asin))

    chosen: list[SelectedCandidate] = []
    brand_counts: dict[str, int] = {}
    for cand in candidates:
        count = brand_counts.get(cand.brand_key, 0)
        if count >= max_per_brand:
            continue
        chosen.append(cand)
        brand_counts[cand.brand_key] = count + 1
        if len(chosen) >= target_count:
            break

    # If strict brand diversity left fewer than target_count, fill remaining slots
    if len(chosen) < target_count:
        picked = {c.parent_asin for c in chosen}
        for cand in candidates:
            if cand.parent_asin in picked:
                continue
            chosen.append(cand)
            if len(chosen) >= target_count:
                break

    return chosen


def load_selected_metadata(meta_path: Path, selected_asins: set[str]) -> dict[str, ProductRecord]:
    """Stream metadata and normalize only the selected parent_asins (drops videos/user_ids)."""
    products: dict[str, ProductRecord] = {}
    with _open_jsonl(meta_path) as f:
        for line in f:
            obj = json.loads(line)
            pa = clean_text(obj.get("parent_asin"))
            if pa not in selected_asins:
                continue
            prod = normalize_product(obj)
            if prod is not None:
                products[pa] = prod
            if len(products) == len(selected_asins):
                break
    return products


def extract_selected_reviews(
    reviews_path: Path,
    selected_asins: set[str],
    *,
    salt: str,
    max_reviews: int | None = None,
    log_every: int = 500_000,
) -> tuple[list[ReviewRecord], int, int]:
    """Stream reviews keeping only selected products; clean & deduplicate without storing user_id."""
    seen_keys: set[str] = set()
    kept: list[ReviewRecord] = []
    skipped = 0
    dups = 0
    scanned = 0
    t0 = time.monotonic()

    with _open_jsonl(reviews_path) as f:
        asin_pattern = (
            re.compile("|".join(re.escape(a) for a in selected_asins))
            if selected_asins
            else None
        )
        for line in f:
            scanned += 1
            if asin_pattern is not None and asin_pattern.search(line) is None:
                if max_reviews and scanned >= max_reviews:
                    break
                continue
            obj = json.loads(line)
            if obj.get("parent_asin") not in selected_asins:
                if max_reviews and scanned >= max_reviews:
                    break
                continue

            rec = normalize_review(obj, salt=salt)
            if rec is None:
                skipped += 1
            elif rec.dedup_key in seen_keys:
                dups += 1
            else:
                seen_keys.add(rec.dedup_key)
                kept.append(rec)

            if log_every and scanned % log_every == 0:
                elapsed = time.monotonic() - t0
                print(
                    f"  [pass 2] scanned {scanned:,} reviews (kept {len(kept):,}, {elapsed:.1f}s)",
                    flush=True,
                )

            if max_reviews and scanned >= max_reviews:
                break

    return kept, skipped, dups


def _enrich_product_stats(
    products: dict[str, ProductRecord],
    reviews: list[ReviewRecord],
) -> None:
    grouped: dict[str, list[ReviewRecord]] = {}
    for r in reviews:
        grouped.setdefault(r.parent_asin, []).append(r)

    for pa, prod in products.items():
        revs = grouped.get(pa, [])
        if not revs:
            continue
        prod.selected_reviews = len(revs)
        prod.active_months = len({r.review_month for r in revs})
        prod.first_review_at = min(r.review_at for r in revs)
        prod.last_review_at = max(r.review_at for r in revs)


def upsert_to_postgres(
    conn: psycopg.Connection,
    products: list[ProductRecord],
    reviews: list[ReviewRecord],
    summary: IngestionSummary,
    notes: str | None = None,
) -> tuple[int, int]:
    """Insert products and reviews idempotently into PostgreSQL."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO ingestion_runs (status, notes) VALUES (%s, %s) RETURNING run_id",
            ("running", notes),
        )
        run_id = cur.fetchone()["run_id"]
    conn.commit()

    products_upserted = 0
    reviews_inserted = 0
    try:
        with conn.cursor() as cur:
            for p in products:
                cur.execute(
                    """
                    INSERT INTO products (
                        parent_asin, title, brand, store, main_category, categories,
                        upc, price, average_rating, rating_number, features, description,
                        active_months, selected_reviews, first_review_at, last_review_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    ON CONFLICT (parent_asin) DO UPDATE SET
                        title = EXCLUDED.title,
                        brand = EXCLUDED.brand,
                        store = EXCLUDED.store,
                        main_category = EXCLUDED.main_category,
                        categories = EXCLUDED.categories,
                        upc = EXCLUDED.upc,
                        price = EXCLUDED.price,
                        average_rating = EXCLUDED.average_rating,
                        rating_number = EXCLUDED.rating_number,
                        features = EXCLUDED.features,
                        description = EXCLUDED.description,
                        active_months = EXCLUDED.active_months,
                        selected_reviews = EXCLUDED.selected_reviews,
                        first_review_at = EXCLUDED.first_review_at,
                        last_review_at = EXCLUDED.last_review_at
                    """,
                    (
                        p.parent_asin,
                        p.title,
                        p.brand,
                        p.store,
                        p.main_category,
                        Jsonb(p.categories),
                        p.upc,
                        p.price,
                        p.average_rating,
                        p.rating_number,
                        Jsonb(p.features),
                        Jsonb(p.description),
                        p.active_months,
                        p.selected_reviews,
                        p.first_review_at,
                        p.last_review_at,
                    ),
                )
                products_upserted += 1

            # Batch insert reviews; ON CONFLICT (dedup_key) DO NOTHING makes reruns idempotent
            batch_size = 1000
            insert_sql = """
                INSERT INTO reviews (
                    dedup_key, parent_asin, asin, rating, title, text,
                    review_ts_ms, review_at, review_month,
                    helpful_vote, verified_purchase, has_images, image_count
                ) VALUES (
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s,
                    %s, %s, %s, %s
                )
                ON CONFLICT (dedup_key) DO NOTHING
            """
            for i in range(0, len(reviews), batch_size):
                chunk = reviews[i : i + batch_size]
                for r in chunk:
                    cur.execute(
                        insert_sql,
                        (
                            r.dedup_key,
                            r.parent_asin,
                            r.asin,
                            r.rating,
                            r.title,
                            r.text,
                            r.review_ts_ms,
                            r.review_at,
                            r.review_month,
                            r.helpful_vote,
                            r.verified_purchase,
                            r.has_images,
                            r.image_count,
                        ),
                    )
                    if cur.rowcount == 1:
                        reviews_inserted += 1

            cur.execute(
                """
                UPDATE ingestion_runs SET
                    finished_at = NOW(),
                    status = 'completed',
                    reviews_scanned = %s,
                    reviews_skipped = %s,
                    duplicates_dropped = %s,
                    products_selected = %s,
                    reviews_loaded = %s
                WHERE run_id = %s
                """,
                (
                    summary.reviews_scanned,
                    summary.reviews_skipped,
                    summary.duplicates_dropped,
                    products_upserted,
                    reviews_inserted,
                    run_id,
                ),
            )
        conn.commit()
    except Exception as exc:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE ingestion_runs SET finished_at = NOW(), status = 'failed', notes = %s WHERE run_id = %s",
                (str(exc)[:1000], run_id),
            )
        conn.commit()
        raise

    return products_upserted, reviews_inserted


def run_ingestion(
    settings: Settings,
    *,
    max_reviews: int | None = None,
    dry_run: bool = False,
    save_selection_cache: bool = True,
) -> tuple[IngestionSummary, list[ProductRecord], list[SelectedCandidate]]:
    """Run the full two-pass streaming ingestion pipeline."""
    t0 = time.monotonic()
    summary = IngestionSummary()

    if not settings.meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {settings.meta_path}")
    if not settings.reviews_path.exists():
        raise FileNotFoundError(f"Reviews file not found: {settings.reviews_path}")

    print(f"Scanning metadata: {settings.meta_path}", flush=True)
    hints, meta_rows = scan_metadata_hints(settings.meta_path)
    summary.meta_rows_scanned = meta_rows
    print(f"  loaded {len(hints):,} unique metadata hints from {meta_rows:,} rows", flush=True)

    print(f"Pass 1 streaming reviews: {settings.reviews_path}", flush=True)
    stats, scanned, min_dt, max_dt = scan_review_stats(
        settings.reviews_path,
        set(hints.keys()),
        max_reviews=max_reviews,
    )
    summary.reviews_scanned = scanned
    summary.dataset_min_at = min_dt
    summary.dataset_max_at = max_dt

    candidates = select_products(
        hints,
        stats,
        target_count=settings.target_product_count,
        min_review_months=settings.min_review_months,
        min_total_reviews=settings.min_total_reviews,
        min_negative_reviews=settings.min_negative_reviews,
        max_per_brand=settings.max_per_brand,
    )
    selected_set = {c.parent_asin for c in candidates}
    summary.selected_asins = [c.parent_asin for c in candidates]
    print(f"Selected {len(candidates)} products (from {len(stats):,} seen)", flush=True)

    if save_selection_cache:
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = settings.cache_dir / "selected_products.json"
        cache_payload: list[dict[str, Any]] = [
            {
                "parent_asin": c.parent_asin,
                "brand_key": c.brand_key,
                "total_reviews": c.total_reviews,
                "neg_reviews": c.neg_reviews,
                "active_months": c.active_months,
                "has_upc": c.has_upc,
                "score": round(c.score, 2),
            }
            for c in candidates
        ]
        cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    products_map = load_selected_metadata(settings.meta_path, selected_set)

    print("Pass 2 extracting reviews for selected products...", flush=True)
    reviews, skipped, dups = extract_selected_reviews(
        settings.reviews_path,
        selected_set,
        salt=settings.user_hash_salt,
        max_reviews=max_reviews,
    )
    summary.reviews_skipped = skipped
    summary.duplicates_dropped = dups

    _enrich_product_stats(products_map, reviews)
    ordered_products = [products_map[pa] for pa in summary.selected_asins if pa in products_map]

    if not dry_run:
        with get_conn(settings) as conn:
            apply_schema(conn)
            p_count, r_count = upsert_to_postgres(
                conn,
                ordered_products,
                reviews,
                summary,
                notes=f"max_reviews={max_reviews}" if max_reviews else "full_stream",
            )
            summary.products_loaded = p_count
            summary.reviews_loaded = r_count
    else:
        summary.products_loaded = len(ordered_products)
        summary.reviews_loaded = len(reviews)

    summary.elapsed_seconds = time.monotonic() - t0
    return summary, ordered_products, candidates
