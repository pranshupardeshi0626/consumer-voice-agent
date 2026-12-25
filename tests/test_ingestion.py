"""Unit tests for Phase 1 ingestion helpers, selection, and streaming logic.

Note: Tests use real public-dataset field shapes and temporary gzipped files built strictly
for validating parsing/dedup/join logic (no synthetic data is loaded into the app DB or demos).
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

from cva.config import Settings
from cva.ingestion.cleaning import (
    clean_text,
    is_likely_non_food,
    make_dedup_key,
    normalize_product,
    normalize_review,
    normalize_upc,
)
from cva.ingestion.pipeline import (
    MetaHint,
    ProductStats,
    run_ingestion,
    select_products,
)


def test_clean_text_strips_html_entities_and_null_bytes() -> None:
    raw = "  Stale\x00 &amp; broken!<br />  <b>Never again</b>  "
    assert clean_text(raw) == "Stale & broken! Never again"
    assert clean_text(None) == ""


def test_normalize_upc_accepts_valid_codes_only() -> None:
    assert normalize_upc("047900117230") == "047900117230"
    assert normalize_upc("047-900-117-230, 999") == "047900117230"
    assert normalize_upc("1234") is None
    assert normalize_upc(None) is None


def test_is_likely_non_food_filters_books() -> None:
    assert is_likely_non_food({"main_category": "Books"}) is True
    assert is_likely_non_food({"author": {"name": "Someone"}}) is True
    assert is_likely_non_food({"subtitle": "Hardcover"}) is True
    assert is_likely_non_food({"main_category": "Grocery"}) is False


def test_normalize_product_drops_videos_and_user_ids() -> None:
    meta = {
        "parent_asin": "B00NE08WM6",
        "title": "Dark Roast Pure Coffee",
        "store": "Luzianne",
        "main_category": "Grocery",
        "categories": ["Grocery & Gourmet Food", "Beverages", "Coffee"],
        "price": 12.5,
        "average_rating": 4.7,
        "rating_number": 9,
        "details": {"Brand": "Luzianne", "UPC": "047900117230"},
        "videos": [{"title": "Demo", "user_id": "/shop/should-not-persist"}],
    }
    prod = normalize_product(meta)
    assert prod is not None
    assert prod.brand == "Luzianne"
    assert prod.upc == "047900117230"
    assert "videos" not in prod.model_dump()
    assert "user_id" not in prod.model_dump()


def test_normalize_review_hashes_user_id_and_never_stores_it() -> None:
    raw = {
        "rating": 1.0,
        "title": "Seal broken",
        "text": "Bag arrived torn open.<br/>Stale inside.",
        "images": [{"small_image_url": "https://example.com/1.jpg"}],
        "asin": "CHILD_ASIN_1",
        "parent_asin": "PARENT_ASIN_1",
        "user_id": "SECRET_REVIEWER_ID_XYZ",
        "timestamp": 1672531200000,  # 2023-01-01T00:00:00Z
        "helpful_vote": 3,
        "verified_purchase": True,
    }
    rec = normalize_review(raw, salt="test-salt")
    assert rec is not None
    dumped = rec.model_dump_json()
    assert "SECRET_REVIEWER_ID_XYZ" not in dumped
    assert rec.asin == "CHILD_ASIN_1"
    assert rec.parent_asin == "PARENT_ASIN_1"
    assert rec.review_month.isoformat() == "2023-01-01"
    assert rec.has_images is True
    assert rec.image_count == 1
    assert len(rec.dedup_key) == 64

    # Same review produces identical dedup_key; different salt produces different key
    rec_same = normalize_review(raw, salt="test-salt")
    assert rec_same is not None and rec_same.dedup_key == rec.dedup_key
    other_key = make_dedup_key(
        salt="other-salt",
        parent_asin=rec.parent_asin,
        asin=rec.asin,
        user_id="SECRET_REVIEWER_ID_XYZ",
        timestamp_ms=rec.review_ts_ms,
        cleaned_text=rec.text,
    )
    assert other_key != rec.dedup_key


def test_normalize_review_rejects_empty_text_and_bad_rating() -> None:
    base = {
        "rating": 2.0,
        "title": "Bad",
        "text": "   <br/>  ",
        "asin": "A1",
        "parent_asin": "P1",
        "user_id": "U1",
        "timestamp": 1672531200000,
    }
    assert normalize_review(base, salt="s") is None
    bad_rating = {**base, "text": "Broken", "rating": 9.0}
    assert normalize_review(bad_rating, salt="s") is None


def test_select_products_enforces_thresholds_and_brand_diversity() -> None:
    hints = {
        "P_A1": MetaHint("P_A1", "brand_a", True, True, True, False),
        "P_A2": MetaHint("P_A2", "brand_a", True, True, True, False),
        "P_A3": MetaHint("P_A3", "brand_a", True, True, True, False),
        "P_B1": MetaHint("P_B1", "brand_b", True, False, True, False),
        "P_BOOK": MetaHint("P_BOOK", "brand_c", True, True, True, True),
        "P_SHORT": MetaHint("P_SHORT", "brand_d", True, True, True, False),
    }
    stats: dict[str, ProductStats] = {}
    for asin in ("P_A1", "P_A2", "P_A3", "P_B1", "P_BOOK"):
        ps = ProductStats()
        for m in range(1, 13):
            for y in (2021, 2022):
                ps.record(1.0 if m <= 2 else 5.0, datetime(y, m, 15, tzinfo=UTC))
        stats[asin] = ps

    # P_SHORT has only 2 active months
    ps_short = ProductStats()
    for _ in range(30):
        ps_short.record(1.0, datetime(2022, 1, 10, tzinfo=UTC))
        ps_short.record(1.0, datetime(2022, 2, 10, tzinfo=UTC))
    stats["P_SHORT"] = ps_short

    selected = select_products(
        hints,
        stats,
        target_count=3,
        min_review_months=24,
        min_total_reviews=20,
        min_negative_reviews=2,
        max_per_brand=1,
    )
    selected_ids = [c.parent_asin for c in selected]
    assert "P_BOOK" not in selected_ids
    assert "P_SHORT" not in selected_ids
    assert "P_B1" in selected_ids  # Brand diversity puts brand_b ahead of 2nd brand_a
    assert len(selected_ids) == 3


def test_pipeline_dry_run_joins_on_parent_asin_and_deduplicates(tmp_path: Path) -> None:
    meta_path = tmp_path / "meta.jsonl.gz"
    rev_path = tmp_path / "reviews.jsonl.gz"

    with gzip.open(meta_path, "wt", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "parent_asin": "PARENT1",
                    "title": "Test Granola",
                    "store": "GranolaCo",
                    "main_category": "Grocery",
                    "categories": ["Grocery & Gourmet Food", "Cereal"],
                    "details": {"Brand": "GranolaCo", "UPC": "012345678905"},
                    "price": 8.99,
                    "average_rating": 4.0,
                    "rating_number": 50,
                    "features": ["Crunchy"],
                    "description": ["Oats"],
                    "videos": [{"user_id": "drop_me"}],
                }
            )
            + "\n"
        )

    base_rev = {
        "rating": 1.0,
        "title": "Too soft",
        "text": "Arrived stale.",
        "images": [],
        "asin": "VARIANT_CHILD",
        "parent_asin": "PARENT1",
        "user_id": "USER_TO_HASH",
        "timestamp": 1672531200000,
        "helpful_vote": 1,
        "verified_purchase": True,
    }
    dup_rev = dict(base_rev)
    with gzip.open(rev_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(base_rev) + "\n")
        f.write(json.dumps(dup_rev) + "\n")
        # Second month review
        r2 = {**base_rev, "timestamp": 1675209600000, "rating": 5.0, "text": "Great crunch!"}
        f.write(json.dumps(r2) + "\n")
        # Empty text skipped
        r3 = {**base_rev, "timestamp": 1675209600001, "text": "   "}
        f.write(json.dumps(r3) + "\n")

    settings = Settings(
        raw_data_dir=tmp_path,
        reviews_file="reviews.jsonl.gz",
        meta_file="meta.jsonl.gz",
        cache_dir=tmp_path / "cache",
        user_hash_salt="unit-test-salt",
        target_product_count=1,
        min_review_months=2,
        min_total_reviews=2,
        min_negative_reviews=1,
    )
    summary, products, _ = run_ingestion(settings, dry_run=True)
    assert summary.reviews_scanned == 4
    assert summary.duplicates_dropped == 1
    assert summary.reviews_skipped == 1
    assert summary.reviews_loaded == 2
    assert len(products) == 1
    assert products[0].parent_asin == "PARENT1"
    assert products[0].active_months == 2
