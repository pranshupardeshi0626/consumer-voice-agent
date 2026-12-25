"""Shared Pydantic schemas across phases."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, Field, field_validator


class ProductRecord(BaseModel):
    parent_asin: str = Field(min_length=1)
    title: str = Field(min_length=1)
    brand: str | None = None
    store: str | None = None
    main_category: str | None = None
    categories: list[str] = Field(default_factory=list)
    upc: str | None = None
    price: Decimal | None = None
    average_rating: float | None = None
    rating_number: int | None = None
    features: list[str] = Field(default_factory=list)
    description: list[str] = Field(default_factory=list)
    active_months: int = 0
    selected_reviews: int = 0
    first_review_at: datetime | None = None
    last_review_at: datetime | None = None


class ReviewRecord(BaseModel):
    dedup_key: str = Field(min_length=64, max_length=64)
    parent_asin: str = Field(min_length=1)
    asin: str = Field(min_length=1)
    rating: float = Field(ge=1.0, le=5.0)
    title: str
    text: str = Field(min_length=1)
    review_ts_ms: int
    review_at: datetime
    review_month: date
    helpful_vote: int = Field(ge=0, default=0)
    verified_purchase: bool = False
    has_images: bool = False
    image_count: int = Field(ge=0, default=0)

    @field_validator("text")
    @classmethod
    def no_null_bytes(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Review text contains null byte")
        return value
