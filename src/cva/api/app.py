"""FastAPI application serving the Consumer Voice Control Tower."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import Numeric, Select, column, desc, func, select, table, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from cva.agents.jobs import enqueue_investigation
from cva.auth import (
    CurrentUser,
    authenticate,
    create_access_token,
    get_current_user,
    require_approver,
)
from cva.automation.replay import BRIEF_VERSION
from cva.config import get_settings
from cva.db import get_pooled_conn
from cva.detection.engine import RULE_VERSION, SAFETY_TYPE, TAGGING_MAX_RATING
from cva.eval.metrics import load_human_labels
from cva.ingestion.imports import (
    MAX_BYTES,
    ImportFormatError,
    ParsedReviews,
    parse_csv,
    parse_rows,
    store_reviews,
    verify_signature,
)
from cva.logging_utils import get_json_logger
from cva.mcp_server.tools import (
    ApprovalRequiredError,
    compare_products_tool,
    create_ticket_gated,
)
from cva.models import (
    Alert,
    Approval,
    FdaRecall,
    IngestionRun,
    Investigation,
    JobRun,
    LlmCache,
    MonthlyMetric,
    Product,
    ProductRecallLink,
    Review,
    ReviewTag,
    Ticket,
    WeeklyBrief,
)
from cva.sa_db import get_db_session
from cva.tagging.estimator import MODEL_PRICING_PER_1M
from cva.tagging.pipeline import PROMPT_VERSION

DATA_TIMEFRAME_NOTE = "Amazon sample data ends in September 2023. Imported reviews may be newer."

logger = get_json_logger("cva.api")


class Page:
    """Shared limit/offset query parameters for list endpoints."""

    def __init__(self, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)) -> None:
        self.limit = limit
        self.offset = offset

    def fetch(self, db: Session, stmt: Select) -> tuple[list[Any], dict[str, int]]:
        """Return this page of rows plus the total number available."""
        total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
        rows = db.execute(stmt.limit(self.limit).offset(self.offset)).all()
        return rows, {"total": total, "limit": self.limit, "offset": self.offset}


def _current_tags() -> tuple[Any, ...]:
    """Limit tag counts to the active prompt and model, so upgrades never double-count reviews."""
    return (
        ReviewTag.prompt_version == PROMPT_VERSION,
        ReviewTag.model == get_settings().llm_model,
    )


class LoginRequest(BaseModel):
    email: str = Field(min_length=3)
    password: str = Field(min_length=1)


class DecisionRequest(BaseModel):
    decision: Literal["approved", "rejected", "needs_evidence"]
    comment: str = Field(default="", max_length=2000)


class FeedbackRequest(BaseModel):
    verdict: Literal["real", "false_alarm", "unsure"]
    comment: str = Field(default="", max_length=2000)


SOURCE_PATTERN = r"^[a-z0-9_-]{2,40}$"
RESERVED_SOURCE = "amazon_2023"


class WebhookPayload(BaseModel):
    source: str = Field(pattern=SOURCE_PATTERN)
    reviews: list[dict[str, Any]] = Field(min_length=1, max_length=500)


async def _read_limited(request: Request) -> bytes:
    """Read a request body, stopping as soon as it is too large."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="The upload is too large.")
    return bytes(body)


def _store(parsed: ParsedReviews, **kwargs: Any) -> dict[str, Any]:
    if kwargs["source"] == RESERVED_SOURCE:
        raise HTTPException(
            status_code=422, detail=f"'{RESERVED_SOURCE}' is a reserved source name."
        )
    if not parsed.rows:
        raise HTTPException(status_code=422, detail="No valid reviews were found.")
    with get_pooled_conn(get_settings().as_role("api")) as conn:
        return store_reviews(conn, parsed, **kwargs)


class CreateTicketRequest(BaseModel):
    """Ticket text always comes from the approved recommendation, so only the ID is accepted."""

    approval_id: int = Field(gt=0)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Consumer Voice Control Tower API",
        version="0.1.0",
        description=DATA_TIMEFRAME_NOTE,
    )

    @app.middleware("http")
    async def structured_logging_middleware(request: Request, call_next):
        req_id = uuid.uuid4().hex[:12]
        t0 = time.monotonic()
        response = await call_next(request)
        duration_ms = round((time.monotonic() - t0) * 1000, 1)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "http_request",
            extra={
                "structured": {
                    "request_id": req_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                }
            },
        )
        return response

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health")
    def health(db: Session = Depends(get_db_session)) -> dict[str, str]:
        """Ready only when the database answers."""
        try:
            db.execute(text("SELECT 1"))
        except SQLAlchemyError as exc:
            logger.error("health_check_failed", extra={"structured": {"error": type(exc).__name__}})
            raise HTTPException(status_code=503, detail="Database unavailable.") from exc
        return {"status": "ok", "data_note": DATA_TIMEFRAME_NOTE}

    @app.post("/api/auth/login")
    def login(
        request: Request,
        payload: LoginRequest,
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        settings = get_settings()
        user = authenticate(
            db,
            email=payload.email,
            password=payload.password,
            ip=request.client.host if request.client else "unknown",
        )
        current = CurrentUser(
            user_id=user.user_id,
            email=user.email,
            display_name=user.display_name,
            role=user.role,  # type: ignore[arg-type]
        )
        token = create_access_token(
            user.user_id,
            token_version=user.token_version,
            secret=settings.jwt_secret,
            expire_minutes=settings.jwt_expire_minutes,
        )
        return {"access_token": token, "token_type": "bearer", "user": current.model_dump()}

    @app.get("/api/auth/me")
    def me(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
        return user.model_dump()

    @app.get("/api/overview")
    def overview(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        open_alerts = (
            db.scalar(
                select(func.count(Alert.alert_id)).where(
                    Alert.status == "open", Alert.rule_version == RULE_VERSION
                )
            )
            or 0
        )
        products_monitored = db.scalar(select(func.count(Product.parent_asin))) or 0
        with_upc = (
            db.scalar(select(func.count(Product.parent_asin)).where(Product.upc.is_not(None))) or 0
        )
        total_reviews = db.scalar(select(func.count(Review.review_id))) or 0
        tagged_reviews = (
            db.scalar(select(func.count(ReviewTag.tag_id)).where(*_current_tags())) or 0
        )
        complaint_tags = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
                    *_current_tags(), ReviewTag.complaint_type != "no_complaint"
                )
            )
            or 0
        )
        verified_quotes = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
                    *_current_tags(),
                    ReviewTag.complaint_type != "no_complaint",
                    ReviewTag.quote_verified.is_(True),
                )
            )
            or 0
        )
        quote_verified_pct = (
            round(100.0 * verified_quotes / complaint_tags, 1) if complaint_tags > 0 else None
        )

        # Monthly review & 1-2 star volume (latest 24 months with reviews)
        monthly_rows = db.execute(
            select(
                Review.review_month,
                func.count(Review.review_id).label("total_reviews"),
                func.count(Review.review_id).filter(Review.rating <= 2.0).label("low_rating_1_2"),
                func.round(func.avg(Review.rating).cast(Numeric(4, 2)), 2).label("avg_rating"),
            )
            .group_by(Review.review_month)
            .order_by(desc(Review.review_month))
            .limit(24)
        ).all()
        monthly_trend = [
            {
                "month": r.review_month.isoformat(),
                "total_reviews": int(r.total_reviews),
                "low_rating_1_2": int(r.low_rating_1_2),
                "avg_rating": float(r.avg_rating) if r.avg_rating is not None else None,
            }
            for r in reversed(monthly_rows)
        ]

        # Top tagged complaint types
        type_rows = db.execute(
            select(ReviewTag.complaint_type, func.count(ReviewTag.tag_id).label("cnt"))
            .where(*_current_tags(), ReviewTag.complaint_type != "no_complaint")
            .group_by(ReviewTag.complaint_type)
            .order_by(desc("cnt"))
        ).all()
        top_types = [{"complaint_type": r.complaint_type, "count": int(r.cnt)} for r in type_rows]

        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "kpis": {
                "open_alerts": int(open_alerts),
                "products_monitored": int(products_monitored),
                "products_with_upc": int(with_upc),
                "total_reviews": int(total_reviews),
                "tagged_reviews": int(tagged_reviews),
                "complaint_tags": int(complaint_tags),
                "quote_verified_pct": quote_verified_pct,
            },
            "monthly_trend": monthly_trend,
            "top_complaint_types": top_types,
        }

    @app.get("/api/products")
    def list_products(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows = db.scalars(select(Product).order_by(desc(Product.selected_reviews))).all()
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "items": [
                {
                    "parent_asin": p.parent_asin,
                    "title": p.title,
                    "brand": p.brand,
                    "upc": p.upc,
                    "average_rating": p.average_rating,
                    "selected_reviews": p.selected_reviews,
                    "active_months": p.active_months,
                    "first_review_at": p.first_review_at.isoformat() if p.first_review_at else None,
                    "last_review_at": p.last_review_at.isoformat() if p.last_review_at else None,
                }
                for p in rows
            ],
        }

    @app.get("/api/products/{parent_asin}")
    def product_detail(
        parent_asin: str,
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        prod = db.get(Product, parent_asin)
        if prod is None:
            raise HTTPException(status_code=404, detail=f"Product {parent_asin} not found.")

        monthly_rows = db.execute(
            select(
                Review.review_month,
                func.count(Review.review_id).label("total_reviews"),
                func.count(Review.review_id).filter(Review.rating <= 2.0).label("low_rating_1_2"),
                func.avg(Review.rating).label("avg_rating"),
            )
            .where(Review.parent_asin == parent_asin)
            .group_by(Review.review_month)
            .order_by(desc(Review.review_month))
            .limit(36)
        ).all()

        breakdown_rows = db.execute(
            select(ReviewTag.complaint_type, func.count(ReviewTag.tag_id).label("cnt"))
            .join(Review, Review.review_id == ReviewTag.review_id)
            .where(
                *_current_tags(),
                Review.parent_asin == parent_asin,
                ReviewTag.complaint_type != "no_complaint",
            )
            .group_by(ReviewTag.complaint_type)
            .order_by(desc("cnt"))
        ).all()

        recall_rows = db.execute(
            select(ProductRecallLink, FdaRecall)
            .join(FdaRecall, FdaRecall.recall_number == ProductRecallLink.recall_number)
            .where(ProductRecallLink.parent_asin == parent_asin)
            .order_by(
                desc(ProductRecallLink.applies_to_product), desc(FdaRecall.recall_initiation_date)
            )
        ).all()

        metrics_rows = db.scalars(
            select(MonthlyMetric)
            .where(MonthlyMetric.parent_asin == parent_asin)
            .order_by(desc(MonthlyMetric.period_month))
            .limit(30)
        ).all()

        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "product": {
                "parent_asin": prod.parent_asin,
                "title": prod.title,
                "brand": prod.brand,
                "upc": prod.upc,
                "price": float(prod.price) if prod.price is not None else None,
                "average_rating": prod.average_rating,
                "selected_reviews": prod.selected_reviews,
                "active_months": prod.active_months,
            },
            "monthly_trend": [
                {
                    "month": r.review_month.isoformat(),
                    "total_reviews": int(r.total_reviews),
                    "low_rating_1_2": int(r.low_rating_1_2),
                    "avg_rating": round(float(r.avg_rating), 2)
                    if r.avg_rating is not None
                    else None,
                }
                for r in reversed(monthly_rows)
            ],
            "complaint_breakdown": [
                {"complaint_type": r.complaint_type, "count": int(r.cnt)} for r in breakdown_rows
            ],
            "recalls": [
                {
                    "source_id": f"FDA:{rec.recall_number}",
                    "recall_number": rec.recall_number,
                    "classification": rec.classification,
                    "status": rec.status,
                    "recalling_firm": rec.recalling_firm,
                    "product_description": rec.product_description,
                    "reason_for_recall": rec.reason_for_recall,
                    "recall_initiation_date": (
                        rec.recall_initiation_date.isoformat()
                        if rec.recall_initiation_date
                        else None
                    ),
                    "match_level": link.match_level,
                    "applies_to_product": link.applies_to_product,
                    "match_reason": link.match_reason,
                }
                for link, rec in recall_rows
            ],
            "monthly_metrics": [
                {
                    "period_month": m.period_month.isoformat(),
                    "complaint_type": m.complaint_type,
                    "complaint_count": m.complaint_count,
                    "total_reviews": m.total_reviews,
                    "complaint_share": m.complaint_share,
                    "baseline_avg_count": m.baseline_avg_count,
                    "relative_rise": m.relative_rise,
                }
                for m in metrics_rows
            ],
        }

    @app.get("/api/compare")
    def compare_products(
        asins: str = Query(..., description="Comma-separated parent_asin values"),
        complaint_type: str | None = None,
        user: CurrentUser = Depends(get_current_user),
    ) -> dict[str, Any]:
        asin_list = [a.strip() for a in asins.split(",") if a.strip()]
        settings = get_settings()
        with get_pooled_conn(settings.as_role("api")) as conn:
            items = compare_products_tool(
                conn,
                model=settings.llm_model,
                parent_asins=asin_list,
                complaint_type=complaint_type,
            )
        return {"data_note": DATA_TIMEFRAME_NOTE, "items": items}

    @app.get("/api/alerts")
    def list_alerts(
        status_filter: str | None = Query(default=None, alias="status"),
        severity: str | None = None,
        hide_cold_start: bool = False,
        rule_version: str = RULE_VERSION,
        page: Page = Depends(),
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        latest_inv_sub = (
            select(
                Investigation.alert_id,
                func.max(Investigation.investigation_id).label("latest_investigation_id"),
            )
            .where(Investigation.alert_id.is_not(None))
            .group_by(Investigation.alert_id)
            .subquery()
        )
        verdicts = table(
            "alert_feedback", column("feedback_id"), column("alert_id"), column("verdict")
        )
        latest_verdict = (
            select(verdicts.c.verdict)
            .where(verdicts.c.alert_id == Alert.alert_id)
            .order_by(verdicts.c.feedback_id.desc())
            .limit(1)
            .correlate(Alert)
            .scalar_subquery()
        )
        stmt = (
            select(
                Alert,
                Product.title,
                Product.brand,
                latest_inv_sub.c.latest_investigation_id,
                latest_verdict.label("feedback"),
            )
            .join(Product, Product.parent_asin == Alert.parent_asin)
            .outerjoin(latest_inv_sub, latest_inv_sub.c.alert_id == Alert.alert_id)
            .where(Alert.rule_version == rule_version)
            .order_by(desc(Alert.period_month), desc(Alert.alert_id))
        )
        if status_filter:
            stmt = stmt.where(Alert.status == status_filter)
        if severity:
            stmt = stmt.where(Alert.alert_severity == severity)
        if hide_cold_start:
            # Never hide safety reports, which often have no earlier baseline
            stmt = stmt.where(
                Alert.relative_rise.is_not(None) | (Alert.complaint_type == SAFETY_TYPE)
            )
        rows, info = page.fetch(db, stmt)
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "page": info,
            "items": [
                {
                    "alert_id": a.alert_id,
                    "parent_asin": a.parent_asin,
                    "product_title": title,
                    "brand": brand,
                    "complaint_type": a.complaint_type,
                    "period_month": a.period_month.isoformat(),
                    "alert_severity": a.alert_severity,
                    "complaint_count": a.complaint_count,
                    "total_reviews": a.total_reviews,
                    "complaint_share": a.complaint_share,
                    "baseline_avg_count": a.baseline_avg_count,
                    "relative_rise": a.relative_rise,
                    "is_cold_start": a.relative_rise is None,
                    "share_delta": a.share_delta,
                    "p_value": a.p_value,
                    "status": a.status,
                    "latest_investigation_id": latest_inv_id,
                    "feedback": feedback,
                }
                for a, title, brand, latest_inv_id, feedback in rows
            ],
        }

    @app.post("/api/alerts/{alert_id}/investigate", status_code=202)
    def investigate_alert(
        alert_id: int,
        approver: CurrentUser = Depends(require_approver),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        """Queue an investigation. Returns the active job if this alert already has one."""
        if db.get(Alert, alert_id) is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
        with get_pooled_conn(get_settings().as_role("api")) as conn:
            job, created = enqueue_investigation(
                conn, alert_id=alert_id, requested_by=approver.email
            )
        return {
            "job_id": job["job_id"],
            "alert_id": alert_id,
            "status": job["status"],
            "already_active": not created,
        }

    @app.post("/api/alerts/{alert_id}/feedback", status_code=201)
    def give_feedback(
        alert_id: int,
        payload: FeedbackRequest,
        approver: CurrentUser = Depends(require_approver),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        """Record whether an alert was a real problem. The newest verdict counts."""
        if db.get(Alert, alert_id) is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
        db.execute(
            text(
                "INSERT INTO alert_feedback (alert_id, verdict, comment, given_by)"
                " VALUES (:alert_id, :verdict, :comment, :given_by)"
            ),
            {
                "alert_id": alert_id,
                "verdict": payload.verdict,
                "comment": payload.comment.strip() or None,
                "given_by": approver.email,
            },
        )
        db.commit()
        return {"alert_id": alert_id, "verdict": payload.verdict}

    @app.post("/api/imports", status_code=201)
    async def import_csv(
        request: Request,
        source: str = Query(pattern=SOURCE_PATTERN),
        filename: str | None = Query(default=None, max_length=200),
        dry_run: bool = False,
        approver: CurrentUser = Depends(require_approver),
    ) -> dict[str, Any]:
        """Import a CSV sent as the request body. dry_run checks it without saving."""
        try:
            parsed = await run_in_threadpool(parse_csv, await _read_limited(request))
        except ImportFormatError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        result: dict[str, Any] = {
            "valid": len(parsed.rows),
            "rejected": len(parsed.errors),
            "errors": parsed.errors[:50],
            "ignored_columns": parsed.ignored_columns,
            "products": len({r.product_id for r in parsed.rows}),
            "reviews_for_ai": sum(r.rating <= TAGGING_MAX_RATING for r in parsed.rows),
        }
        if not dry_run:
            result |= await run_in_threadpool(
                _store, parsed, source=source, uploaded_by=approver.email, filename=filename
            )
        return result

    @app.get("/api/imports")
    def list_imports(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows = db.execute(
            text(
                """
                SELECT b.*, (SELECT count(*) FROM reviews r
                             WHERE r.import_batch_id = b.batch_id AND r.rating <= :max_rating
                               AND NOT EXISTS (SELECT 1 FROM review_tags t
                                               WHERE t.review_id = r.review_id
                                                 AND t.prompt_version = :prompt
                                                 AND t.model = :model)) AS untagged
                FROM import_batches b ORDER BY b.batch_id DESC LIMIT 20
                """
            ),
            {
                "max_rating": TAGGING_MAX_RATING,
                "prompt": PROMPT_VERSION,
                "model": get_settings().llm_model,
            },
        ).mappings()
        return {"items": [dict(r) for r in rows]}

    @app.post("/api/webhooks/reviews", status_code=202)
    async def review_webhook(
        request: Request,
        x_cva_timestamp: str = Header(default=""),
        x_cva_signature: str = Header(default=""),
    ) -> dict[str, Any]:
        """Receive reviews from another system. Requests must be signed with WEBHOOK_SECRET."""
        secret = get_settings().webhook_secret
        if not secret:
            raise HTTPException(status_code=404, detail="The review webhook is not enabled.")
        body = await _read_limited(request)
        if not verify_signature(
            secret=secret, timestamp=x_cva_timestamp, body=body, signature=x_cva_signature
        ):
            raise HTTPException(status_code=401, detail="Invalid or expired signature.")
        try:
            payload = WebhookPayload.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail="Expected a source and 1 to 500 reviews."
            ) from exc
        parsed = parse_rows(payload.reviews)
        stored = await run_in_threadpool(
            _store, parsed, source=payload.source, uploaded_by="webhook"
        )
        return stored | {"rejected": len(parsed.errors), "errors": parsed.errors[:50]}

    @app.get("/api/jobs/{job_id}")
    def get_job(
        job_id: int,
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        row = (
            db.execute(
                text(
                    "SELECT job_id, alert_id, status, attempts, investigation_id, error_message"
                    " FROM investigation_jobs WHERE job_id = :job_id"
                ),
                {"job_id": job_id},
            )
            .mappings()
            .first()
        )
        if row is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
        return dict(row)

    @app.get("/api/investigations")
    def list_investigations(
        page: Page = Depends(),
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows, info = page.fetch(
            db,
            select(Investigation, Product.title, Product.brand)
            .join(Product, Product.parent_asin == Investigation.parent_asin)
            .order_by(desc(Investigation.investigation_id)),
        )
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "page": info,
            "items": [
                {
                    "investigation_id": inv.investigation_id,
                    "alert_id": inv.alert_id,
                    "parent_asin": inv.parent_asin,
                    "product_title": title,
                    "brand": brand,
                    "complaint_type": inv.complaint_type,
                    "period_month": inv.period_month.isoformat() if inv.period_month else None,
                    "status": inv.status,
                    "retries_used": inv.retries_used,
                    "steps_used": inv.steps_used,
                    "headline": (inv.recommendation_json or {}).get("headline", ""),
                    "urgency": (inv.recommendation_json or {}).get("urgency", "low"),
                    "created_at": inv.created_at.isoformat(),
                }
                for inv, title, brand in rows
            ],
        }

    @app.get("/api/investigations/{investigation_id}")
    def get_investigation(
        investigation_id: int,
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        inv = db.get(Investigation, investigation_id)
        if inv is None:
            raise HTTPException(
                status_code=404, detail=f"Investigation {investigation_id} not found."
            )
        prod = db.get(Product, inv.parent_asin)

        # Pull actual cited review records referenced in recommendation/findings
        cited_raw: list[str] = list((inv.recommendation_json or {}).get("cited_sources") or [])
        for hyp in (inv.findings_json or {}).get("hypotheses") or []:
            cited_raw.extend(hyp.get("source_ids") or [])
        rev_ids = sorted(
            {
                int(s.split(":", 1)[1])
                for s in cited_raw
                if isinstance(s, str) and s.startswith("REV:") and s.split(":", 1)[1].isdigit()
            }
        )
        evidence_reviews: list[dict[str, Any]] = []
        if rev_ids:
            settings = get_settings()
            rows = db.execute(
                select(Review, ReviewTag)
                .outerjoin(
                    ReviewTag,
                    (ReviewTag.review_id == Review.review_id)
                    & (ReviewTag.prompt_version == PROMPT_VERSION)
                    & (ReviewTag.model == settings.llm_model),
                )
                .where(Review.review_id.in_(rev_ids))
            ).all()
            photos: dict[int, list[dict[str, Any]]] = {}
            for p in db.execute(
                text(
                    "SELECT review_id, url, problem_visible, complaint_type, description"
                    " FROM review_photos WHERE review_id = ANY(:ids) AND status = 'checked'"
                    " ORDER BY photo_id"
                ),
                {"ids": rev_ids},
            ).mappings():
                photos.setdefault(p["review_id"], []).append(dict(p))
            seen: set[int] = set()
            for r, t in rows:
                if r.review_id in seen:
                    continue
                seen.add(r.review_id)
                evidence_reviews.append(
                    {
                        "source_id": f"REV:{r.review_id}",
                        "review_month": r.review_month.isoformat(),
                        "rating": r.rating,
                        "title": r.title,
                        "text": r.text,
                        "complaint_type": t.complaint_type if t else None,
                        "severity": t.severity if t else None,
                        "exact_quote": t.exact_quote if t else None,
                        "quote_verified": t.quote_verified if t else None,
                        "photos": photos.get(r.review_id, []),
                    }
                )

        approvals = db.scalars(
            select(Approval)
            .where(Approval.investigation_id == investigation_id)
            .order_by(desc(Approval.decided_at))
        ).all()

        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "investigation": {
                "investigation_id": inv.investigation_id,
                "alert_id": inv.alert_id,
                "parent_asin": inv.parent_asin,
                "product_title": prod.title if prod else inv.parent_asin,
                "brand": prod.brand if prod else None,
                "complaint_type": inv.complaint_type,
                "period_month": inv.period_month.isoformat() if inv.period_month else None,
                "status": inv.status,
                "retries_used": inv.retries_used,
                "steps_used": inv.steps_used,
                "findings": inv.findings_json,
                "checker": inv.checker_json,
                "recommendation": inv.recommendation_json,
                "trace": inv.trace_json,
                "created_at": inv.created_at.isoformat(),
            },
            "evidence_reviews": evidence_reviews,
            "approvals": [
                {
                    "approval_id": a.approval_id,
                    "decision": a.decision,
                    "decided_by": a.decided_by,
                    "decision_source": a.decision_source,
                    "comment": a.comment,
                    "decided_at": a.decided_at.isoformat(),
                }
                for a in approvals
            ],
        }

    @app.post("/api/investigations/{investigation_id}/decisions", status_code=201)
    def submit_decision(
        investigation_id: int,
        payload: DecisionRequest,
        approver: CurrentUser = Depends(require_approver),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        # Ticket creation takes the same lock, so decisions and tickets never race
        db.execute(select(func.lock_investigation(investigation_id)))
        inv = db.get(Investigation, investigation_id)
        if inv is None:
            raise HTTPException(
                status_code=404, detail=f"Investigation {investigation_id} not found."
            )

        approval = Approval(
            investigation_id=inv.investigation_id,
            alert_id=inv.alert_id,
            decision=payload.decision,
            decided_by=approver.email,
            decision_source="human_ui",
            comment=payload.comment.strip() or None,
        )
        db.add(approval)
        if inv.alert_id is not None:
            alert = db.scalar(select(Alert).where(Alert.alert_id == inv.alert_id).with_for_update())
            if alert is not None and alert.status != "ticket_created":
                alert.status = payload.decision
        db.commit()
        db.refresh(approval)
        return {
            "approval_id": approval.approval_id,
            "investigation_id": approval.investigation_id,
            "decision": approval.decision,
            "decided_by": approval.decided_by,
            "decision_source": approval.decision_source,
            "comment": approval.comment,
            "decided_at": approval.decided_at.isoformat(),
        }

    @app.post("/api/tickets", status_code=201)
    def create_ticket(
        payload: CreateTicketRequest,
        approver: CurrentUser = Depends(require_approver),
    ) -> dict[str, Any]:
        settings = get_settings().as_role("api")
        try:
            with get_pooled_conn(settings) as conn:
                return create_ticket_gated(
                    conn,
                    approval_id=payload.approval_id,
                )
        except ApprovalRequiredError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get("/api/tickets")
    def list_tickets(
        page: Page = Depends(),
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows, info = page.fetch(
            db,
            select(Ticket, Product.title.label("product_title"))
            .join(Product, Product.parent_asin == Ticket.parent_asin)
            .order_by(desc(Ticket.ticket_id)),
        )
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "page": info,
            "items": [
                {
                    "ticket_id": t.ticket_id,
                    "approval_id": t.approval_id,
                    "investigation_id": t.investigation_id,
                    "parent_asin": t.parent_asin,
                    "product_title": prod_title,
                    "title": t.title,
                    "body": t.body,
                    "priority": t.priority,
                    "status": t.status,
                    "cited_sources": t.cited_sources,
                    "owner_team": t.owner_team,
                    "due_date": t.due_date.isoformat() if t.due_date else None,
                    "created_at": t.created_at.isoformat(),
                }
                for t, prod_title in rows
            ],
        }

    @app.get("/api/approvals")
    def list_approvals(
        page: Page = Depends(),
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows, info = page.fetch(db, select(Approval).order_by(desc(Approval.approval_id)))
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "page": info,
            "items": [
                {
                    "approval_id": a.approval_id,
                    "investigation_id": a.investigation_id,
                    "alert_id": a.alert_id,
                    "decision": a.decision,
                    "decided_by": a.decided_by,
                    "decision_source": a.decision_source,
                    "comment": a.comment,
                    "decided_at": a.decided_at.isoformat(),
                }
                for (a,) in rows
            ],
        }

    @app.get("/api/briefs")
    def list_briefs(
        page: Page = Depends(),
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows, info = page.fetch(
            db,
            select(WeeklyBrief)
            .where(WeeklyBrief.brief_version == BRIEF_VERSION)
            .order_by(desc(WeeklyBrief.week_end)),
        )
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "page": info,
            "items": [
                {
                    "brief_id": b.brief_id,
                    "week_start": b.week_start.isoformat(),
                    "week_end": b.week_end.isoformat(),
                    "period_month": b.period_month.isoformat(),
                    "headline": b.headline,
                    "summary_md": b.summary_md,
                    "stats": b.stats_json,
                }
                for (b,) in rows
            ],
        }

    @app.get("/api/quality")
    def quality(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        total_tags = db.scalar(select(func.count(ReviewTag.tag_id)).where(*_current_tags())) or 0
        complaint_tags = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
                    *_current_tags(), ReviewTag.complaint_type != "no_complaint"
                )
            )
            or 0
        )
        verified_quotes = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
                    *_current_tags(),
                    ReviewTag.complaint_type != "no_complaint",
                    ReviewTag.quote_verified.is_(True),
                )
            )
            or 0
        )
        rejected_quotes = complaint_tags - verified_quotes

        # Real cached LLM token totals + published-rate paid cost estimate
        cache_rows = db.execute(
            select(
                LlmCache.model,
                func.count(LlmCache.cache_key).label("batches"),
                func.coalesce(func.sum(LlmCache.input_tokens), 0).label("in_tok"),
                func.coalesce(func.sum(LlmCache.output_tokens), 0).label("out_tok"),
            ).group_by(LlmCache.model)
        ).all()
        llm_usage = []
        for r in cache_rows:
            in_rate, out_rate = MODEL_PRICING_PER_1M.get(r.model, (0.30, 1.50))
            est_usd = (int(r.in_tok) / 1_000_000) * in_rate + (
                int(r.out_tok) / 1_000_000
            ) * out_rate
            llm_usage.append(
                {
                    "model": r.model,
                    "cached_batches": int(r.batches),
                    "input_tokens": int(r.in_tok),
                    "output_tokens": int(r.out_tok),
                    "est_paid_cost_usd": round(est_usd, 6),
                }
            )

        # Real eval CSV status (never invents precision/recall before hand-labeling)
        eval_csv = Path("data/eval/labeling_sample.csv")
        eval_status: dict[str, Any] = {
            "exists": eval_csv.exists(),
            "total": 0,
            "labeled": 0,
            "blank": 0,
        }
        if eval_csv.exists():
            labels, total, unlabeled, invalid = load_human_labels(eval_csv)
            eval_status = {
                "exists": True,
                "total": total,
                "labeled": len(labels),
                "blank": unlabeled,
                "invalid": invalid,
            }

        usage = (
            db.execute(
                text(
                    "SELECT task_name, count(*) AS calls, sum(input_tokens) AS input_tokens,"
                    " sum(output_tokens) AS output_tokens, sum(est_cost_usd)::float AS est_cost_usd,"
                    " coalesce(sum(est_cost_usd) FILTER"
                    " (WHERE created_at >= date_trunc('day', NOW(), 'UTC')), 0)::float AS today_usd"
                    " FROM llm_usage_logs WHERE created_at > NOW() - INTERVAL '30 days'"
                    " GROUP BY task_name ORDER BY est_cost_usd DESC"
                )
            )
            .mappings()
            .all()
        )

        feedback = db.execute(
            text(
                """
                SELECT a.complaint_type, count(*) FILTER (WHERE f.verdict = 'real') AS real,
                       count(*) FILTER (WHERE f.verdict = 'false_alarm') AS false_alarm,
                       count(*) FILTER (WHERE f.verdict = 'unsure') AS unsure
                FROM (SELECT DISTINCT ON (alert_id) alert_id, verdict FROM alert_feedback
                      ORDER BY alert_id, feedback_id DESC) f
                JOIN alerts a USING (alert_id)
                WHERE a.rule_version = :rule
                GROUP BY a.complaint_type ORDER BY a.complaint_type
                """
            ),
            {"rule": RULE_VERSION},
        ).mappings()
        deliveries = db.execute(
            text(
                "SELECT channel, status, count(*) AS count, max(error_message) AS last_error"
                " FROM notifications GROUP BY channel, status ORDER BY channel, status"
            )
        ).mappings()

        ingestion_runs = db.scalars(
            select(IngestionRun).order_by(desc(IngestionRun.run_id)).limit(10)
        ).all()
        job_runs = db.scalars(select(JobRun).order_by(desc(JobRun.job_run_id)).limit(20)).all()

        return {
            "data_note": DATA_TIMEFRAME_NOTE,
            "tagging": {
                "total_tags": int(total_tags),
                "complaint_tags": int(complaint_tags),
                "verified_quotes": int(verified_quotes),
                "rejected_quotes": int(rejected_quotes),
                "quote_verified_pct": (
                    round(100.0 * verified_quotes / complaint_tags, 1)
                    if complaint_tags > 0
                    else None
                ),
            },
            "eval_csv": eval_status,
            "llm_usage": llm_usage,
            "alert_feedback": [dict(r) for r in feedback],
            "notifications": [dict(r) for r in deliveries],
            "ai_spend": {
                "today_usd": sum(u["today_usd"] for u in usage),
                "daily_budget_usd": get_settings().llm_daily_budget_usd,
                "last_30_days": [dict(u) for u in usage],
            },
            "ingestion_runs": [
                {
                    "run_id": r.run_id,
                    "status": r.status,
                    "reviews_scanned": r.reviews_scanned,
                    "duplicates_dropped": r.duplicates_dropped,
                    "reviews_loaded": r.reviews_loaded,
                    "started_at": r.started_at.isoformat(),
                }
                for r in ingestion_runs
            ],
            "job_runs": [
                {
                    "job_run_id": j.job_run_id,
                    "job_name": j.job_name,
                    "status": j.status,
                    "attempts": j.attempts,
                    "duration_ms": j.duration_ms,
                    "error_message": j.error_message,
                    "started_at": j.started_at.isoformat(),
                }
                for j in job_runs
            ],
        }

    return app


app = create_app()
