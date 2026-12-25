"""Pydantic schemas for structured LLM review tagging."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ComplaintType = Literal[
    "safety_illness",
    "expired_stale",
    "packaging_damage",
    "quality_taste",
    "wrong_missing_item",
    "other_complaint",
    "no_complaint",
]

Severity = Literal["none", "low", "medium", "high", "critical"]

COMPLAINT_TYPES: tuple[ComplaintType, ...] = (
    "safety_illness",
    "expired_stale",
    "packaging_damage",
    "quality_taste",
    "wrong_missing_item",
    "other_complaint",
    "no_complaint",
)

SEVERITIES: tuple[Severity, ...] = ("none", "low", "medium", "high", "critical")


class ReviewTagItem(BaseModel):
    """Single review classification returned by the LLM (strict schema)."""

    model_config = ConfigDict(extra="forbid")

    review_id: int = Field(description="Exact integer review_id from the input batch.")
    complaint_type: ComplaintType = Field(
        description=(
            "Primary complaint category: safety_illness, expired_stale, packaging_damage, "
            "quality_taste, wrong_missing_item, other_complaint, or no_complaint."
        )
    )
    severity: Severity = Field(
        description="Severity: none (only for no_complaint), low, medium, high, or critical."
    )
    exact_quote: str | None = Field(
        default=None,
        description=(
            "Exact verbatim substring copied character-for-character from that review's "
            "title or text proving the complaint. Null when complaint_type is no_complaint."
        ),
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Self-estimated confidence between 0.0 and 1.0.",
    )


class BatchTagResponse(BaseModel):
    """Batched tagging response containing one item per input review."""

    model_config = ConfigDict(extra="forbid")

    tags: list[ReviewTagItem]


class ValidatedTag(BaseModel):
    """Post-validation tag record ready for database persistence."""

    review_id: int
    complaint_type: ComplaintType
    severity: Severity
    exact_quote: str | None
    raw_quote: str | None
    quote_verified: bool
    rejection_reason: str | None
    confidence: float | None
