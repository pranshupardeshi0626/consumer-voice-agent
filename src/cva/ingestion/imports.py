"""Validates and stores reviews from CSV files and webhooks. No AI calls happen here."""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from cva.ingestion.cleaning import clean_text, normalize_upc

MAX_ROWS = 10_000
MAX_BYTES = 10 * 1024 * 1024
SIGNATURE_MAX_AGE_SECONDS = 300
REQUIRED_COLUMNS = ("product_id", "product_title", "review_date", "rating", "review_text")
OPTIONAL_COLUMNS = ("brand", "upc", "review_title", "external_id", "verified_purchase", "photo_urls")

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Only clearly formatted phone numbers, so lot numbers and UPCs stay readable
_PHONE_RE = re.compile(
    r"(?<![\w-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\) ?|\d{3}[.-])\d{3}[.-]\d{4}(?![\w-])"
)


class ImportFormatError(ValueError):
    """The whole file is unusable, for example because a column is missing."""


def redact_contact_details(text: str) -> str:
    return _PHONE_RE.sub("[phone removed]", _EMAIL_RE.sub("[email removed]", text))


class ReviewIn(BaseModel):
    """One incoming review."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    product_id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    product_title: str = Field(min_length=1, max_length=500)
    review_date: date
    rating: float = Field(ge=1, le=5)
    review_text: str = Field(min_length=1, max_length=10_000)
    brand: str | None = Field(default=None, max_length=200)
    upc: str | None = None
    review_title: str = Field(default="", max_length=500)
    external_id: str | None = Field(default=None, max_length=200)
    verified_purchase: bool = False
    photo_urls: list[str] = Field(default_factory=list, max_length=3)

    @field_validator("photo_urls", mode="before")
    @classmethod
    def _split_links(cls, value: Any) -> Any:
        return value.split() if isinstance(value, str) else value

    @field_validator("photo_urls", mode="after")
    @classmethod
    def _https_links(cls, value: list[str]) -> list[str]:
        if any(not re.fullmatch(r"https://\S{4,1000}", url) for url in value):
            raise ValueError("must be https:// links separated by spaces")
        return value

    @field_validator("product_title", "brand", mode="after")
    @classmethod
    def _clean(cls, value: str | None) -> str | None:
        return clean_text(value) if value else value

    @field_validator("review_text", "review_title", mode="after")
    @classmethod
    def _clean_and_redact(cls, value: str) -> str:
        return redact_contact_details(clean_text(value))

    @field_validator("review_text", "product_title", mode="after")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value:
            raise ValueError("is empty")
        return value

    @field_validator("review_date", mode="after")
    @classmethod
    def _plausible_date(cls, value: date) -> date:
        # Allow one day ahead, because sources use different time zones
        if not date(2000, 1, 1) <= value <= datetime.now(UTC).date() + timedelta(days=1):
            raise ValueError("must be between 2000-01-01 and today")
        return value

    def dedup_key(self, source: str) -> str:
        """Same review from the same source gives the same key, so re-imports are harmless."""
        identity = (
            ["id", self.external_id]
            if self.external_id
            else [
                "content",
                self.product_id,
                self.review_date.isoformat(),
                str(self.rating),
                self.review_title.lower(),
                self.review_text.lower(),
            ]
        )
        return hashlib.sha256("\x1f".join(["import", source, *identity]).encode()).hexdigest()


@dataclass
class ParsedReviews:
    rows: list[ReviewIn] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    ignored_columns: list[str] = field(default_factory=list)


def parse_rows(raw_rows: list[Any], *, first_row: int = 1) -> ParsedReviews:
    """Validate each row separately, so one bad row never blocks the rest."""
    out = ParsedReviews()
    for number, raw in enumerate(raw_rows, start=first_row):
        try:
            out.rows.append(ReviewIn.model_validate(raw))
        except ValidationError as exc:
            first = exc.errors(include_input=False, include_url=False)[0]
            column = str(first["loc"][0]) if first["loc"] else "row"
            out.errors.append({"row": number, "column": column, "problem": first["msg"]})
    return out


def parse_csv(content: bytes) -> ParsedReviews:
    if len(content) > MAX_BYTES:
        raise ImportFormatError(f"The file is larger than {MAX_BYTES // 1024 // 1024} MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ImportFormatError("Save the file as UTF-8 CSV and try again.") from exc
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        headers = [(h or "").strip().lower() for h in reader.fieldnames or []]
        missing = [c for c in REQUIRED_COLUMNS if c not in headers]
        if missing:
            raise ImportFormatError(f"Missing required columns: {', '.join(missing)}")
        if len(set(headers)) != len(headers):
            raise ImportFormatError("Two columns have the same name.")
        reader.fieldnames = headers
        rows = []
        for row in reader:
            if len(rows) >= MAX_ROWS:
                raise ImportFormatError(f"The file has more than {MAX_ROWS:,} rows. Split it up.")
            # Blank optional cells mean "not given"
            rows.append({k: v for k, v in row.items() if k and isinstance(v, str) and v.strip()})
    except csv.Error as exc:
        raise ImportFormatError(f"This is not a valid CSV file: {exc}") from exc
    parsed = parse_rows(rows, first_row=2)  # Row 1 is the header, as shown in a spreadsheet
    parsed.ignored_columns = [
        h for h in headers if h and h not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    ]
    return parsed


def verify_signature(*, secret: str, timestamp: str, body: bytes, signature: str) -> bool:
    """Check an HMAC-SHA256 of "<timestamp>.<body>" and reject old requests."""
    if not timestamp.isdigit() or abs(time.time() - int(timestamp)) > SIGNATURE_MAX_AGE_SECONDS:
        return False
    expected = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return hmac.compare_digest(f"sha256={expected.hexdigest()}".encode(), signature.encode())


def store_reviews(
    conn: psycopg.Connection,
    parsed: ParsedReviews,
    *,
    source: str,
    uploaded_by: str,
    filename: str | None = None,
) -> dict[str, Any]:
    """Save valid rows as one batch for the worker. Existing products are never changed."""
    products = {
        r.product_id: {
            "id": r.product_id,
            "title": r.product_title,
            "brand": r.brand,
            "upc": normalize_upc(r.upc),
        }
        for r in reversed(parsed.rows)
    }
    conn.execute(
        "INSERT INTO products (parent_asin, title, brand, store, upc)"
        " SELECT id, title, brand, %s, upc"
        " FROM jsonb_to_recordset(%s) AS p(id TEXT, title TEXT, brand TEXT, upc TEXT)"
        " ORDER BY id ON CONFLICT (parent_asin) DO NOTHING",
        (source, Jsonb(list(products.values()))),
    )
    payload = [
        {
            "key": r.dedup_key(source),
            "product": r.product_id,
            "rating": r.rating,
            "title": r.review_title,
            "body": r.review_text,
            "day": r.review_date.isoformat(),
            "verified": r.verified_purchase,
            "photos": r.photo_urls,
        }
        for r in parsed.rows
    ]
    # The count is filled in first because reviews need the batch ID
    keys = [p["key"] for p in payload]
    conn.execute("SELECT pg_advisory_xact_lock(hashtext('review_import'))")
    existing = conn.execute(
        "SELECT count(*) AS n FROM reviews WHERE dedup_key = ANY(%s)", (keys,)
    ).fetchone()["n"]
    inserted = len(set(keys)) - existing
    batch_id = conn.execute(
        "INSERT INTO import_batches (source, filename, uploaded_by, rows_total, inserted,"
        " duplicates, rejected) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING batch_id",
        (
            source,
            filename,
            uploaded_by,
            len(parsed.rows) + len(parsed.errors),
            inserted,
            len(parsed.rows) - inserted,
            len(parsed.errors),
        ),
    ).fetchone()["batch_id"]
    conn.execute(
        """
        INSERT INTO reviews (dedup_key, parent_asin, asin, rating, title, text, review_ts_ms,
                             review_at, review_month, verified_purchase, has_images, image_count,
                             source, import_batch_id)
        SELECT key, product, product, rating, title, body,
               (EXTRACT(EPOCH FROM day::timestamp AT TIME ZONE 'UTC') * 1000)::bigint,
               day::timestamp AT TIME ZONE 'UTC', date_trunc('month', day)::date, verified,
               jsonb_array_length(photos) > 0, jsonb_array_length(photos), %s, %s
        FROM jsonb_to_recordset(%s) AS r(key TEXT, product TEXT, rating REAL, title TEXT,
                                         body TEXT, day DATE, verified BOOLEAN,
                                         photos JSONB)
        ON CONFLICT (dedup_key) DO NOTHING
        """,
        (source, batch_id, Jsonb(payload)),
    )
    conn.execute(
        "INSERT INTO review_photos (review_id, url)"
        " SELECT r.review_id, url FROM jsonb_to_recordset(%s) AS p(key TEXT, photos JSONB)"
        " JOIN reviews r ON r.dedup_key = p.key AND r.import_batch_id = %s"
        " CROSS JOIN LATERAL jsonb_array_elements_text(p.photos) AS url ON CONFLICT DO NOTHING",
        (Jsonb([p for p in payload if p["photos"]]), batch_id),
    )
    return {"batch_id": batch_id, "inserted": inserted, "duplicates": len(parsed.rows) - inserted}
