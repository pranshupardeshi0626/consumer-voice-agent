"""Pure cleaning, privacy-safe deduplication, and record-normalization helpers."""

from __future__ import annotations

import hashlib
import html
import re
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from cva.schemas import ProductRecord, ReviewRecord

_HTML_BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_DIGIT_RE = re.compile(r"\D+")


def clean_text(raw: Any) -> str:
    """Decode HTML entities, strip HTML tags/null bytes, and collapse whitespace."""
    if raw is None:
        return ""
    text = str(raw)
    if not text:
        return ""
    text = text.replace("\x00", "")
    text = html.unescape(text)
    text = _HTML_BR_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_upc(raw: Any) -> str | None:
    """Normalize a UPC/GTIN string to digits only (keep 8-14 digit codes)."""
    if raw is None:
        return None
    # Some details.UPC fields contain multiple comma/space-separated values; take the first valid token
    parts = re.split(r"[,;/\s]+", str(raw).strip())
    for part in parts:
        digits = _NON_DIGIT_RE.sub("", part)
        if 8 <= len(digits) <= 14:
            return digits
    return None


def make_dedup_key(
    *,
    salt: str,
    parent_asin: str,
    asin: str,
    user_id: str,
    timestamp_ms: int,
    cleaned_text: str,
) -> str:
    """Compute a one-way salted SHA-256 dedup key so raw user_id is never persisted."""
    norm_text = cleaned_text.lower()
    payload = f"{salt}|{parent_asin}|{asin}|{user_id}|{timestamp_ms}|{norm_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ms_to_utc_datetime(ts_ms: int) -> datetime:
    """Convert Unix epoch milliseconds to a timezone-aware UTC datetime."""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)


def datetime_to_month(dt: datetime) -> date:
    """Return the first day of the UTC calendar month for grouping."""
    utc_dt = dt.astimezone(UTC)
    return date(utc_dt.year, utc_dt.month, 1)


def is_likely_non_food(meta: dict[str, Any]) -> bool:
    """Filter out miscategorized books/digital media occasionally present in Grocery metadata."""
    if meta.get("author") or meta.get("subtitle"):
        return True
    main_cat = (meta.get("main_category") or "").strip().lower()
    return main_cat in {"books", "audible audiobooks", "kindle store", "digital music", "movies & tv"}


def extract_brand(meta: dict[str, Any]) -> str | None:
    """Prefer details.Brand, falling back to store."""
    details = meta.get("details")
    if isinstance(details, dict):
        for key in ("Brand", "Manufacturer"):
            val = clean_text(details.get(key))
            if val:
                return val
    store = clean_text(meta.get("store"))
    return store or None


def normalize_product(
    meta: dict[str, Any],
    *,
    active_months: int = 0,
    selected_reviews: int = 0,
    first_review_at: datetime | None = None,
    last_review_at: datetime | None = None,
) -> ProductRecord | None:
    """Normalize a raw metadata dict into a ProductRecord (drops videos/user_ids)."""
    parent_asin = clean_text(meta.get("parent_asin"))
    title = clean_text(meta.get("title"))
    if not parent_asin or not title:
        return None

    details = meta.get("details") if isinstance(meta.get("details"), dict) else {}
    upc = normalize_upc(details.get("UPC"))

    price_val: Decimal | None = None
    raw_price = meta.get("price")
    if raw_price is not None:
        try:
            d = Decimal(str(raw_price)).quantize(Decimal("0.01"))
            if d >= 0:
                price_val = d
        except (InvalidOperation, ValueError):
            price_val = None

    categories = [clean_text(c) for c in (meta.get("categories") or []) if clean_text(c)]
    features = [clean_text(f) for f in (meta.get("features") or []) if clean_text(f)]
    description = [clean_text(d) for d in (meta.get("description") or []) if clean_text(d)]

    avg_rating = meta.get("average_rating")
    rating_number = meta.get("rating_number")

    return ProductRecord(
        parent_asin=parent_asin,
        title=title,
        brand=extract_brand(meta),
        store=clean_text(meta.get("store")) or None,
        main_category=clean_text(meta.get("main_category")) or None,
        categories=categories,
        upc=upc,
        price=price_val,
        average_rating=float(avg_rating) if isinstance(avg_rating, (int, float)) else None,
        rating_number=int(rating_number) if isinstance(rating_number, (int, float)) else None,
        features=features,
        description=description,
        active_months=active_months,
        selected_reviews=selected_reviews,
        first_review_at=first_review_at,
        last_review_at=last_review_at,
    )


def normalize_review(raw: dict[str, Any], *, salt: str) -> ReviewRecord | None:
    """Normalize a raw review dict into a ReviewRecord without retaining raw user_id."""
    parent_asin = clean_text(raw.get("parent_asin"))
    asin = clean_text(raw.get("asin")) or parent_asin
    user_id = str(raw.get("user_id") or "")
    cleaned_title = clean_text(raw.get("title"))
    cleaned_text = clean_text(raw.get("text"))
    raw_rating = raw.get("rating")
    raw_ts = raw.get("timestamp")

    if not parent_asin or not cleaned_text:
        return None
    if not isinstance(raw_rating, (int, float)) or not (1.0 <= float(raw_rating) <= 5.0):
        return None
    if not isinstance(raw_ts, (int, float)) or raw_ts <= 0:
        return None

    ts_ms = int(raw_ts)
    review_at = ms_to_utc_datetime(ts_ms)
    # Guard against corrupt timestamps outside reasonable Amazon history
    if review_at.year < 1995 or review_at.year > 2024:
        return None

    images = raw.get("images")
    image_count = len(images) if isinstance(images, list) else 0
    helpful_vote = raw.get("helpful_vote")
    helpful_int = max(0, int(helpful_vote)) if isinstance(helpful_vote, (int, float)) else 0

    dedup_key = make_dedup_key(
        salt=salt,
        parent_asin=parent_asin,
        asin=asin,
        user_id=user_id,
        timestamp_ms=ts_ms,
        cleaned_text=cleaned_text,
    )

    return ReviewRecord(
        dedup_key=dedup_key,
        parent_asin=parent_asin,
        asin=asin,
        rating=float(raw_rating),
        title=cleaned_title,
        text=cleaned_text,
        review_ts_ms=ts_ms,
        review_at=review_at,
        review_month=datetime_to_month(review_at),
        helpful_vote=helpful_int,
        verified_purchase=bool(raw.get("verified_purchase", False)),
        has_images=image_count > 0,
        image_count=image_count,
    )
