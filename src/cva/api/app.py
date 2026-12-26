"""FastAPI application serving the Consumer Voice Control Tower (historical data ends 2023)."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import Numeric, desc, func, select
from sqlalchemy.orm import Session

from cva.agents.graph import build_investigation_graph
from cva.agents.store import save_investigation
from cva.auth import (
    CurrentUser,
    LoginRateLimiter,
    create_access_token,
    get_current_user,
    require_approver,
    verify_password,
)
from cva.config import get_settings
from cva.db import get_conn
from cva.eval.metrics import load_human_labels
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
    User,
    WeeklyBrief,
)
from cva.providers.base import ProviderError, RateLimitError
from cva.providers.factory import get_embedding_provider, get_llm_provider
from cva.rag.retriever import retrieve_evidence
from cva.sa_db import get_db_session
from cva.tagging.estimator import MODEL_PRICING_PER_1M
from cva.tagging.pipeline import PROMPT_VERSION

DATA_TIMEFRAME_NOTE = "Historical replay: data ends in September 2023 (not live monitoring)."

logger = get_json_logger("cva.api")


class LoginRequest(BaseModel):
    email: str = Field(min_length=3)
    password: str = Field(min_length=1)


class DecisionRequest(BaseModel):
    decision: Literal["approved", "rejected", "needs_evidence"]
    comment: str = Field(default="", max_length=2000)


class CreateTicketRequest(BaseModel):
    approval_id: int = Field(gt=0)
    title: str = Field(min_length=3, max_length=300)
    body: str = Field(min_length=3, max_length=5000)
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    cited_sources: list[str] = Field(default_factory=list)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Consumer Voice Control Tower API",
        version="0.1.0",
        description=DATA_TIMEFRAME_NOTE,
    )
    login_limiter = LoginRateLimiter(max_attempts=5, window_seconds=60.0)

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

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "data_note": DATA_TIMEFRAME_NOTE}

    @app.post("/api/auth/login")
    def login(
        request: Request,
        payload: LoginRequest,
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        settings = get_settings()
        email = payload.email.strip().lower()
        client_host = request.client.host if request.client else "unknown"
        rate_key = f"{client_host}:{email}"
        login_limiter.check_allowed(rate_key)

        user = db.scalar(select(User).where(func.lower(User.email) == email))
        if user is None or not verify_password(payload.password, user.password_hash):
            login_limiter.record_failure(rate_key)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )
        login_limiter.reset(rate_key)
        current = CurrentUser(
            user_id=user.user_id,
            email=user.email,
            display_name=user.display_name,
            role=user.role,  # type: ignore[arg-type]
        )
        token = create_access_token(
            current,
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
        open_alerts = db.scalar(select(func.count(Alert.alert_id)).where(Alert.status == "open")) or 0
        products_monitored = db.scalar(select(func.count(Product.parent_asin))) or 0
        with_upc = (
            db.scalar(select(func.count(Product.parent_asin)).where(Product.upc.is_not(None))) or 0
        )
        total_reviews = db.scalar(select(func.count(Review.review_id))) or 0
        tagged_reviews = db.scalar(select(func.count(func.distinct(ReviewTag.review_id)))) or 0
        complaint_tags = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
                    ReviewTag.complaint_type != "no_complaint"
                )
            )
            or 0
        )
        verified_quotes = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
                    ReviewTag.complaint_type != "no_complaint",
                    ReviewTag.quote_verified.is_(True),
                )
            )
            or 0
        )
        quote_verified_pct = (
            round(100.0 * verified_quotes / complaint_tags, 1) if complaint_tags > 0 else None
        )

        # Monthly review & 1-2 star volume (last 24 months ending Sep 2023)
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
            .where(ReviewTag.complaint_type != "no_complaint")
            .group_by(ReviewTag.complaint_type)
            .order_by(desc("cnt"))
        ).all()
        top_types = [
            {"complaint_type": r.complaint_type, "count": int(r.cnt)} for r in type_rows
        ]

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
            .where(Review.parent_asin == parent_asin, ReviewTag.complaint_type != "no_complaint")
            .group_by(ReviewTag.complaint_type)
            .order_by(desc("cnt"))
        ).all()

        recall_rows = db.execute(
            select(ProductRecallLink, FdaRecall)
            .join(FdaRecall, FdaRecall.recall_number == ProductRecallLink.recall_number)
            .where(ProductRecallLink.parent_asin == parent_asin)
            .order_by(desc(ProductRecallLink.applies_to_product), desc(FdaRecall.recall_initiation_date))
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
                    "avg_rating": round(float(r.avg_rating), 2) if r.avg_rating is not None else None,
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
        with get_conn(settings) as conn:
            items = compare_products_tool(
                conn,
                parent_asins=asin_list,
                complaint_type=complaint_type,
            )
        return {"data_note": DATA_TIMEFRAME_NOTE, "items": items}

    @app.get("/api/alerts")
    def list_alerts(
        status_filter: str | None = Query(default=None, alias="status"),
        severity: str | None = None,
        hide_cold_start: bool = False,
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
        stmt = (
            select(Alert, Product.title, Product.brand, latest_inv_sub.c.latest_investigation_id)
            .join(Product, Product.parent_asin == Alert.parent_asin)
            .outerjoin(latest_inv_sub, latest_inv_sub.c.alert_id == Alert.alert_id)
            .order_by(desc(Alert.period_month), desc(Alert.created_at))
        )
        if status_filter:
            stmt = stmt.where(Alert.status == status_filter)
        if severity:
            stmt = stmt.where(Alert.alert_severity == severity)
        if hide_cold_start:
            stmt = stmt.where(Alert.relative_rise.is_not(None))
        rows = db.execute(stmt).all()
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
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
                    "status": a.status,
                    "latest_investigation_id": latest_inv_id,
                }
                for a, title, brand, latest_inv_id in rows
            ],
        }

    @app.post("/api/alerts/{alert_id}/investigate", status_code=201)
    def investigate_alert(
        alert_id: int,
        approver: CurrentUser = Depends(require_approver),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        """Run RAG (as_of_month=alert.period_month) + LangGraph investigation for a real alert."""
        alert = db.get(Alert, alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
        prod = db.get(Product, alert.parent_asin)
        if prod is None:
            raise HTTPException(status_code=404, detail=f"Product {alert.parent_asin} not found.")

        settings = get_settings()
        query = alert.complaint_type.replace("_", " ")
        with get_conn(settings) as conn:
            try:
                emb = get_embedding_provider(settings)
                bundle = retrieve_evidence(
                    conn,
                    parent_asin=alert.parent_asin,
                    query=query,
                    embedding_provider=emb,
                    complaint_type=alert.complaint_type,
                    as_of_month=alert.period_month,
                    prompt_version=PROMPT_VERSION,
                    tag_model=settings.llm_model,
                    top_k=8,
                )
                llm = get_llm_provider(settings)
                graph = build_investigation_graph(llm)
                result = graph.invoke(
                    {
                        "product_title": prod.title,
                        "product_brand": prod.brand,
                        "complaint_type": alert.complaint_type,
                        "period_month": alert.period_month.isoformat(),
                        "bundle": bundle,
                        "min_reviews": 2,
                        "max_retries": 2,
                        "max_steps": 6,
                        "retries_used": 0,
                        "steps_used": 0,
                        "trace": [],
                    }
                )
            except RateLimitError as exc:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="AI provider rate limit / daily quota reached. Retry later.",
                ) from exc
            except ProviderError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"AI provider error: {exc}",
                ) from exc
            inv_id = save_investigation(
                conn,
                parent_asin=alert.parent_asin,
                complaint_type=alert.complaint_type,
                period_month=alert.period_month,
                state=result,
                alert_id=alert.alert_id,
            )

        return {
            "investigation_id": inv_id,
            "alert_id": alert.alert_id,
            "parent_asin": alert.parent_asin,
            "outcome": result["writer_output"]["outcome"],
            "reviews_retrieved": len(bundle.reviews),
            "matched_recalls": len(bundle.matched_recalls),
            "contextual_recalls": len(bundle.contextual_recalls),
        }

    @app.get("/api/investigations")
    def list_investigations(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows = db.execute(
            select(Investigation, Product.title, Product.brand)
            .join(Product, Product.parent_asin == Investigation.parent_asin)
            .order_by(desc(Investigation.created_at))
        ).all()
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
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
            raise HTTPException(status_code=404, detail=f"Investigation {investigation_id} not found.")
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
        # Row-level lock prevents concurrent conflicting approvals/status overwrites
        inv = db.scalar(
            select(Investigation)
            .where(Investigation.investigation_id == investigation_id)
            .with_for_update()
        )
        if inv is None:
            raise HTTPException(status_code=404, detail=f"Investigation {investigation_id} not found.")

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
            alert = db.scalar(
                select(Alert).where(Alert.alert_id == inv.alert_id).with_for_update()
            )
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
        settings = get_settings()
        try:
            with get_conn(settings) as conn:
                return create_ticket_gated(
                    conn,
                    approval_id=payload.approval_id,
                    title=payload.title,
                    body=payload.body,
                    priority=payload.priority,
                    cited_sources=payload.cited_sources,
                )
        except ApprovalRequiredError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get("/api/tickets")
    def list_tickets(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows = db.execute(
            select(Ticket, Product.title)
            .join(Product, Product.parent_asin == Ticket.parent_asin)
            .order_by(desc(Ticket.created_at))
        ).all()
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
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
                    "created_at": t.created_at.isoformat(),
                }
                for t, prod_title in rows
            ],
        }

    @app.get("/api/approvals")
    def list_approvals(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows = db.scalars(select(Approval).order_by(desc(Approval.decided_at))).all()
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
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
                for a in rows
            ],
        }

    @app.get("/api/briefs")
    def list_briefs(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        rows = db.scalars(select(WeeklyBrief).order_by(desc(WeeklyBrief.week_end))).all()
        return {
            "data_note": DATA_TIMEFRAME_NOTE,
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
                for b in rows
            ],
        }

    @app.get("/api/quality")
    def quality(
        user: CurrentUser = Depends(get_current_user),
        db: Session = Depends(get_db_session),
    ) -> dict[str, Any]:
        total_tags = db.scalar(select(func.count(ReviewTag.tag_id))) or 0
        complaint_tags = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
                    ReviewTag.complaint_type != "no_complaint"
                )
            )
            or 0
        )
        verified_quotes = (
            db.scalar(
                select(func.count(ReviewTag.tag_id)).where(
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
            est_usd = (int(r.in_tok) / 1_000_000) * in_rate + (int(r.out_tok) / 1_000_000) * out_rate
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
        eval_status: dict[str, Any] = {"exists": eval_csv.exists(), "total": 0, "labeled": 0, "blank": 0}
        if eval_csv.exists():
            labels, total, unlabeled, invalid = load_human_labels(eval_csv)
            eval_status = {
                "exists": True,
                "total": total,
                "labeled": len(labels),
                "blank": unlabeled,
                "invalid": invalid,
            }

        ingestion_runs = db.scalars(select(IngestionRun).order_by(desc(IngestionRun.run_id)).limit(10)).all()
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
