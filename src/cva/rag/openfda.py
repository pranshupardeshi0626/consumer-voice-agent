"""openFDA Food Enforcement API client and strict deterministic product-recall matcher.

Safety & grounding rule:
- Never claim a recall applies to a product unless match_level is 'exact_upc' or
  'strong_brand_product' (applies_to_product=True).
- Unmatched recalls returned by broad brand/category searches are tagged 'contextual_only'
  (applies_to_product=False).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Any

import psycopg
import requests
from psycopg.types.json import Jsonb

OPENFDA_ENFORCEMENT_URL = "https://api.fda.gov/food/enforcement.json"

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_NON_DIGIT_RE = re.compile(r"\D+")
# Digit runs joined by single spaces or hyphens, e.g. "0-12345-67890-5"
_DIGIT_GROUP_RE = re.compile(r"\d+(?:[ \-]\d+)*")

# Generic grocery words excluded from product-title matching to avoid false positives
_STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "all", "new", "free", "pack",
    "count", "bags", "bag", "box", "boxes", "can", "cans", "jar", "bottle", "pouch",
    "ounces", "ounce", "pound", "pounds", "lbs", "size", "single", "case", "bulk",
    "tea", "teas", "teabags", "coffee", "food", "foods", "mix", "bar", "bars",
    "organic", "natural", "gluten", "flavor", "flavored", "original", "classic",
    "herbal", "black", "green", "white", "sweet", "spicy", "hot", "cold", "zero",
    "sugar", "caffeine", "inc", "llc", "corp", "company", "america", "usa", "global",
    "products", "group", "brands", "dba", "services",
    # Certification, dietary, and packaging boilerplate that causes false product matches
    "non", "gmo", "usda", "vegan", "vegetarian", "kosher", "halal", "keto", "paleo",
    "certified", "verified", "project", "fair", "trade", "dairy", "soy", "nut", "raw",
    "pure", "whole", "real", "fresh", "premium", "serving", "servings", "net", "sold",
    "individually", "wrapped", "pieces", "gram", "grams", "unit", "units", "made",
    "product", "flavors", "variety", "assorted", "item",
    # Processing descriptors commonly listed inside ingredient lists of unrelated SKUs
    "dried", "sun", "roasted", "toasted", "powder", "powdered", "ground", "sliced",
}


@dataclass(frozen=True)
class RecallMatch:
    recall_number: str
    match_level: str  # 'exact_upc' | 'strong_brand_product' | 'contextual_only'
    applies_to_product: bool
    match_reason: str


def _parse_fda_date(raw: str | None) -> date | None:
    if not raw or len(raw) != 8 or not raw.isdigit():
        return None
    try:
        return date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
    except ValueError:
        return None


def _tokenize_distinctive(text: str | None) -> set[str]:
    if not text:
        return set()
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return {tok for tok in cleaned.split() if len(tok) >= 3 and tok not in _STOP_WORDS and not tok.isdigit()}


def _contains_upc(text: str, upc: str) -> bool:
    """True if text holds this UPC as a complete number, ignoring leading zeros.

    Matches only on digit-run boundaries, so unrelated numbers never merge into a UPC.
    """
    target = upc.lstrip("0")
    for group in _DIGIT_GROUP_RE.findall(text):
        runs = re.split(r"[ \-]", group)
        for start in range(len(runs)):
            joined = ""
            for run in runs[start:]:
                joined += run
                if len(joined) > 14:
                    break
                if len(joined) >= 10 and joined.lstrip("0") == target:
                    return True
    return False


def match_recall_to_product(
    *,
    product_title: str,
    product_brand: str | None,
    product_upc: str | None,
    recall: dict[str, Any],
    as_of_date: date | None = None,
) -> RecallMatch:
    """Strictly determine whether an openFDA enforcement record matches a specific product."""
    recall_number = str(recall.get("recall_number") or "UNKNOWN")
    prod_desc = str(recall.get("product_description") or "")
    firm = str(recall.get("recalling_firm") or "")
    code_info = str(recall.get("code_info") or "")
    init_date = _parse_fda_date(recall.get("recall_initiation_date"))

    # Guard against future recall leakage during historical replay
    if as_of_date is not None and init_date is not None and init_date > as_of_date:
        return RecallMatch(
            recall_number=recall_number,
            match_level="contextual_only",
            applies_to_product=False,
            match_reason=f"recall_date_{init_date.isoformat()}_after_as_of_{as_of_date.isoformat()}",
        )

    # 1. Highest confidence: exact UPC match in code_info or product_description
    if product_upc:
        norm_upc = _NON_DIGIT_RE.sub("", product_upc)
        if len(norm_upc) >= 10 and (
            _contains_upc(code_info, norm_upc) or _contains_upc(prod_desc, norm_upc)
        ):
            return RecallMatch(
                recall_number=recall_number,
                match_level="exact_upc",
                applies_to_product=True,
                match_reason=f"UPC {norm_upc} found verbatim in openFDA code_info/description",
            )

    # 2. Strong brand + distinctive product-title overlap
    brand_tokens = _tokenize_distinctive(product_brand)
    title_tokens = _tokenize_distinctive(product_title)
    recall_brand_tokens = _tokenize_distinctive(f"{firm} {prod_desc}")
    recall_desc_tokens = _tokenize_distinctive(prod_desc)

    brand_overlap = brand_tokens & recall_brand_tokens
    title_non_brand = title_tokens - brand_tokens
    title_overlap = title_non_brand & recall_desc_tokens

    if brand_tokens and brand_tokens.issubset(recall_brand_tokens) and len(title_overlap) >= 2:
        matched = sorted(title_overlap)[:5]
        return RecallMatch(
            recall_number=recall_number,
            match_level="strong_brand_product",
            applies_to_product=True,
            match_reason=(
                f"Full brand match ({sorted(brand_overlap)}) + "
                f"{len(title_overlap)} distinctive title tokens ({matched})"
            ),
        )

    # 3. Default safe stance: contextual only — do NOT claim this recall applies to the product
    return RecallMatch(
        recall_number=recall_number,
        match_level="contextual_only",
        applies_to_product=False,
        match_reason=(
            f"Insufficient match (brand_overlap={sorted(brand_overlap)}, "
            f"title_overlap={sorted(title_overlap)[:5]})"
        ),
    )


def fetch_openfda_recalls(
    query: str,
    *,
    api_key: str = "",
    max_records: int = 1000,
    page_size: int = 100,
    timeout_seconds: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch every matching openFDA food recall, page by page. Returns [] when none match.

    Raises instead of silently dropping recalls when a query exceeds max_records.
    """
    records: list[dict[str, Any]] = []
    while True:
        page = _fetch_openfda_page(
            query,
            api_key=api_key,
            limit=page_size,
            skip=len(records),
            timeout_seconds=timeout_seconds,
        )
        records.extend(page)
        if len(page) < page_size:
            return records
        if len(records) >= max_records:
            raise RuntimeError(f"openFDA returned over {max_records} recalls for query={query!r}")


def _fetch_openfda_page(
    query: str,
    *,
    api_key: str,
    limit: int,
    skip: int,
    timeout_seconds: float,
) -> list[dict[str, Any]]:
    clean_q = re.sub(r'["\\]', "", query).strip()
    if not clean_q:
        return []
    search_expr = f'(recalling_firm:"{clean_q}" OR product_description:"{clean_q}")'
    params: dict[str, str] = {
        "search": search_expr,
        "limit": str(max(1, min(limit, 100))),
        "sort": "recall_initiation_date:desc",
    }
    if skip:
        params["skip"] = str(skip)
    if api_key:
        params["api_key"] = api_key

    last_err: str = ""
    for attempt in range(3):
        try:
            resp = requests.get(OPENFDA_ENFORCEMENT_URL, params=params, timeout=timeout_seconds)
        except requests.RequestException as exc:
            last_err = type(exc).__name__
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
                continue
            raise RuntimeError(f"openFDA network error ({last_err}) for query={clean_q!r}") from exc

        if resp.status_code == 404:
            # openFDA returns HTTP 404 when a valid search yields zero records
            return []
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(0.5 * (2**attempt))
            continue
        if not resp.ok:
            # Never include full URL (which may contain api_key) in error messages
            raise RuntimeError(
                f"openFDA request failed with HTTP {resp.status_code} for query={clean_q!r}"
            )
        payload = resp.json()
        return list(payload.get("results") or [])

    raise RuntimeError(f"openFDA request exhausted retries for query={clean_q!r}")


def upsert_recalls_and_links(
    conn: psycopg.Connection,
    *,
    parent_asin: str,
    product_title: str,
    product_brand: str | None,
    product_upc: str | None,
    recalls: list[dict[str, Any]],
    as_of_date: date | None = None,
) -> list[RecallMatch]:
    """Store fetched openFDA records and explicit strict match links in PostgreSQL."""
    matches: list[RecallMatch] = []
    with conn.cursor() as cur:
        for r in recalls:
            recall_number = str(r.get("recall_number") or "").strip()
            if not recall_number:
                continue
            cur.execute(
                """
                INSERT INTO fda_recalls (
                    recall_number, event_id, status, classification, recalling_firm,
                    product_description, reason_for_recall, code_info,
                    distribution_pattern, voluntary_mandated,
                    recall_initiation_date, report_date, raw_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (recall_number) DO UPDATE SET
                    status = EXCLUDED.status,
                    classification = EXCLUDED.classification,
                    recalling_firm = EXCLUDED.recalling_firm,
                    product_description = EXCLUDED.product_description,
                    reason_for_recall = EXCLUDED.reason_for_recall,
                    code_info = EXCLUDED.code_info,
                    distribution_pattern = EXCLUDED.distribution_pattern,
                    recall_initiation_date = EXCLUDED.recall_initiation_date,
                    report_date = EXCLUDED.report_date,
                    raw_json = EXCLUDED.raw_json,
                    fetched_at = NOW()
                """,
                (
                    recall_number,
                    r.get("event_id"),
                    r.get("status"),
                    r.get("classification"),
                    r.get("recalling_firm"),
                    r.get("product_description"),
                    r.get("reason_for_recall"),
                    r.get("code_info"),
                    r.get("distribution_pattern"),
                    r.get("voluntary_mandated"),
                    _parse_fda_date(r.get("recall_initiation_date")),
                    _parse_fda_date(r.get("report_date")),
                    Jsonb(r),
                ),
            )
            m = match_recall_to_product(
                product_title=product_title,
                product_brand=product_brand,
                product_upc=product_upc,
                recall=r,
                as_of_date=as_of_date,
            )
            cur.execute(
                """
                INSERT INTO product_recall_links (
                    parent_asin, recall_number, match_level, applies_to_product, match_reason
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (parent_asin, recall_number) DO UPDATE SET
                    match_level = EXCLUDED.match_level,
                    applies_to_product = EXCLUDED.applies_to_product,
                    match_reason = EXCLUDED.match_reason,
                    checked_at = NOW()
                """,
                (parent_asin, m.recall_number, m.match_level, m.applies_to_product, m.match_reason),
            )
            matches.append(m)
    conn.commit()
    return matches
