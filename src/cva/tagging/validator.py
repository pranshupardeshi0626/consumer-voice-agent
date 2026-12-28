"""Strict post-LLM validation: schema consistency, ID allowlist, and exact-quote check."""

from __future__ import annotations

import re
import unicodedata

from cva.tagging.schemas import BatchTagResponse, ReviewTagItem, ValidatedTag

_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    # The same accented letter can be stored in two ways
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def validate_single_tag(
    item: ReviewTagItem,
    *,
    review_title: str,
    review_text: str,
) -> ValidatedTag:
    """Verify exact quote appears verbatim in the review and enforce no_complaint invariants."""
    raw_quote = item.exact_quote.strip() if item.exact_quote else None

    if item.complaint_type == "no_complaint":
        # Enforce consistent severity and empty quote for non-complaints
        reason = None
        if item.severity != "none":
            reason = f"normalized_severity_from_{item.severity}_to_none"
        return ValidatedTag(
            review_id=item.review_id,
            complaint_type="no_complaint",
            severity="none",
            exact_quote=None,
            raw_quote=raw_quote,
            quote_verified=True,
            rejection_reason=reason,
            confidence=item.confidence,
        )

    # Complaint review: quote is mandatory and must appear verbatim in title or text
    severity = item.severity if item.severity != "none" else "low"
    severity_note = "bumped_severity_none_to_low" if item.severity == "none" else None

    # Two characters can be a full word in Chinese or Japanese
    if not raw_quote or len(raw_quote) < (3 if raw_quote.isascii() else 2):
        return ValidatedTag(
            review_id=item.review_id,
            complaint_type=item.complaint_type,
            severity=severity,
            exact_quote=None,
            raw_quote=raw_quote,
            quote_verified=False,
            rejection_reason="missing_or_too_short_quote",
            confidence=item.confidence,
        )

    source_combined = f"{review_title}\n{review_text}"
    norm_quote = _norm_ws(raw_quote)
    norm_source = _norm_ws(source_combined)

    if raw_quote in review_text or raw_quote in review_title or norm_quote in norm_source:
        return ValidatedTag(
            review_id=item.review_id,
            complaint_type=item.complaint_type,
            severity=severity,
            exact_quote=raw_quote,
            raw_quote=raw_quote,
            quote_verified=True,
            rejection_reason=severity_note,
            confidence=item.confidence,
        )

    return ValidatedTag(
        review_id=item.review_id,
        complaint_type=item.complaint_type,
        severity=severity,
        exact_quote=None,
        raw_quote=raw_quote,
        quote_verified=False,
        rejection_reason="quote_not_found_in_review",
        confidence=item.confidence,
    )


def validate_batch_response(
    raw_json: str,
    *,
    expected_reviews: dict[int, tuple[str, str]],
) -> tuple[list[ValidatedTag], list[int], list[int]]:
    """Parse and validate a batched JSON response.

    Returns:
        (validated_tags, missing_review_ids, unexpected_review_ids)
    """
    parsed = BatchTagResponse.model_validate_json(raw_json)
    validated: list[ValidatedTag] = []
    seen_ids: set[int] = set()
    unexpected_ids: list[int] = []

    for item in parsed.tags:
        if item.review_id not in expected_reviews:
            # Prompt injection defense: reject any ID not explicitly in the input batch
            unexpected_ids.append(item.review_id)
            continue
        if item.review_id in seen_ids:
            continue
        seen_ids.add(item.review_id)
        title, text = expected_reviews[item.review_id]
        validated.append(validate_single_tag(item, review_title=title, review_text=text))

    missing_ids = [rid for rid in expected_reviews if rid not in seen_ids]
    return validated, missing_ids, unexpected_ids
