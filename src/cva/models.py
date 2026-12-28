"""SQLAlchemy 2.0 ORM models matching sql/init.sql (preserving Phases 1-7 tables)."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from cva.sa_db import Base


class Product(Base):
    __tablename__ = "products"

    parent_asin: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    brand: Mapped[str | None] = mapped_column(Text)
    store: Mapped[str | None] = mapped_column(Text)
    main_category: Mapped[str | None] = mapped_column(Text)
    categories: Mapped[list[str]] = mapped_column(JSONB, default=list)
    upc: Mapped[str | None] = mapped_column(Text)
    price: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))
    average_rating: Mapped[float | None] = mapped_column(Float)
    rating_number: Mapped[int | None] = mapped_column(Integer)
    active_months: Mapped[int] = mapped_column(Integer, default=0)
    selected_reviews: Mapped[int] = mapped_column(Integer, default=0)
    first_review_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_review_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Review(Base):
    __tablename__ = "reviews"

    review_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    parent_asin: Mapped[str] = mapped_column(ForeignKey("products.parent_asin"), nullable=False)
    asin: Mapped[str] = mapped_column(Text, nullable=False)
    rating: Mapped[float] = mapped_column(Float, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    review_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    review_month: Mapped[date] = mapped_column(Date, nullable=False)
    verified_purchase: Mapped[bool] = mapped_column(Boolean, default=False)
    helpful_vote: Mapped[int] = mapped_column(Integer, default=0)


class ReviewTag(Base):
    __tablename__ = "review_tags"

    tag_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    review_id: Mapped[int] = mapped_column(ForeignKey("reviews.review_id"), nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    complaint_type: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(Text, nullable=False)
    exact_quote: Mapped[str | None] = mapped_column(Text)
    quote_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    rejection_reason: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float | None] = mapped_column(Float)
    tagged_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MonthlyMetric(Base):
    __tablename__ = "monthly_metrics"

    metric_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    parent_asin: Mapped[str] = mapped_column(ForeignKey("products.parent_asin"), nullable=False)
    period_month: Mapped[date] = mapped_column(Date, nullable=False)
    complaint_type: Mapped[str] = mapped_column(Text, nullable=False)
    total_reviews: Mapped[int] = mapped_column(Integer, nullable=False)
    tagged_reviews: Mapped[int] = mapped_column(Integer, nullable=False)
    complaint_count: Mapped[int] = mapped_column(Integer, nullable=False)
    complaint_share: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_avg_count: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_avg_share: Mapped[float] = mapped_column(Float, nullable=False)
    relative_rise: Mapped[float | None] = mapped_column(Float)
    share_delta: Mapped[float] = mapped_column(Float, nullable=False)


class Alert(Base):
    __tablename__ = "alerts"

    alert_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    parent_asin: Mapped[str] = mapped_column(ForeignKey("products.parent_asin"), nullable=False)
    complaint_type: Mapped[str] = mapped_column(Text, nullable=False)
    period_month: Mapped[date] = mapped_column(Date, nullable=False)
    rule_version: Mapped[str] = mapped_column(Text, nullable=False)
    alert_severity: Mapped[str] = mapped_column(Text, nullable=False)
    complaint_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_reviews: Mapped[int] = mapped_column(Integer, nullable=False)
    complaint_share: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_avg_count: Mapped[float] = mapped_column(Float, nullable=False)
    relative_rise: Mapped[float | None] = mapped_column(Float)
    share_delta: Mapped[float] = mapped_column(Float, nullable=False)
    p_value: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class FdaRecall(Base):
    __tablename__ = "fda_recalls"

    recall_number: Mapped[str] = mapped_column(Text, primary_key=True)
    classification: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    recalling_firm: Mapped[str | None] = mapped_column(Text)
    product_description: Mapped[str | None] = mapped_column(Text)
    reason_for_recall: Mapped[str | None] = mapped_column(Text)
    recall_initiation_date: Mapped[date | None] = mapped_column(Date)


class ProductRecallLink(Base):
    __tablename__ = "product_recall_links"

    parent_asin: Mapped[str] = mapped_column(ForeignKey("products.parent_asin"), primary_key=True)
    recall_number: Mapped[str] = mapped_column(
        ForeignKey("fda_recalls.recall_number"), primary_key=True
    )
    match_level: Mapped[str] = mapped_column(Text, nullable=False)
    applies_to_product: Mapped[bool] = mapped_column(Boolean, nullable=False)
    match_reason: Mapped[str] = mapped_column(Text, nullable=False)


class Investigation(Base):
    __tablename__ = "investigations"

    investigation_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    alert_id: Mapped[int | None] = mapped_column(ForeignKey("alerts.alert_id"))
    parent_asin: Mapped[str] = mapped_column(ForeignKey("products.parent_asin"), nullable=False)
    complaint_type: Mapped[str] = mapped_column(Text, nullable=False)
    period_month: Mapped[date | None] = mapped_column(Date)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    retries_used: Mapped[int] = mapped_column(Integer, default=0)
    steps_used: Mapped[int] = mapped_column(Integer, default=0)
    findings_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    checker_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    recommendation_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    trace_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Approval(Base):
    __tablename__ = "approvals"

    approval_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    investigation_id: Mapped[int] = mapped_column(
        ForeignKey("investigations.investigation_id"), nullable=False
    )
    alert_id: Mapped[int | None] = mapped_column(ForeignKey("alerts.alert_id"))
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    decided_by: Mapped[str] = mapped_column(Text, nullable=False)
    decision_source: Mapped[str] = mapped_column(Text, nullable=False, default="human_ui")
    comment: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Ticket(Base):
    __tablename__ = "tickets"

    ticket_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    approval_id: Mapped[int] = mapped_column(
        ForeignKey("approvals.approval_id"), unique=True, nullable=False
    )
    investigation_id: Mapped[int] = mapped_column(
        ForeignKey("investigations.investigation_id"), nullable=False
    )
    parent_asin: Mapped[str] = mapped_column(ForeignKey("products.parent_asin"), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    priority: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    cited_sources: Mapped[list[str]] = mapped_column(JSONB, default=list)
    owner_team: Mapped[str | None] = mapped_column(Text)
    due_date: Mapped[date | None] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    email: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(Text, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    token_version: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class WeeklyBrief(Base):
    __tablename__ = "weekly_briefs"

    brief_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    week_start: Mapped[date] = mapped_column(Date, nullable=False)
    week_end: Mapped[date] = mapped_column(Date, nullable=False)
    period_month: Mapped[date] = mapped_column(Date, nullable=False)
    brief_version: Mapped[str] = mapped_column(Text, default="b1.0")
    headline: Mapped[str] = mapped_column(Text, nullable=False)
    summary_md: Mapped[str] = mapped_column(Text, nullable=False)
    stats_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class JobRun(Base):
    __tablename__ = "job_runs"

    job_run_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    job_name: Mapped[str] = mapped_column(Text, nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=1)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"

    run_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    reviews_scanned: Mapped[int] = mapped_column(BigInteger, default=0)
    reviews_skipped: Mapped[int] = mapped_column(BigInteger, default=0)
    duplicates_dropped: Mapped[int] = mapped_column(BigInteger, default=0)
    products_selected: Mapped[int] = mapped_column(Integer, default=0)
    reviews_loaded: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str | None] = mapped_column(Text)


class LlmCache(Base):
    __tablename__ = "llm_cache"

    cache_key: Mapped[str] = mapped_column(Text, primary_key=True)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
