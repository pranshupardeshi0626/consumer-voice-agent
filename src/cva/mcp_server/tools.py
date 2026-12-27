"""Core service implementations for the 4 MCP tools (strictly NO approval-creation tool!).

Tools:
- search_reviews: semantic pgvector search returning cited REV:<id> evidence
- get_trend: pure-code monthly review/complaint metrics (zero LLM)
- compare_products: side-by-side comparison across parent_asin values
- create_ticket: BLOCKED in code unless a verified human 'approved' record exists
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from cva.providers.base import EmbeddingProvider
from cva.rag.retriever import search_similar_reviews
from cva.tagging.pipeline import PROMPT_VERSION

_DISALLOWED_APPROVERS = {"", "agent", "llm", "system", "bot", "auto", "mcp", "ai", "writer", "checker"}
_DUE_DAYS = {"critical": 1, "high": 3, "medium": 7, "low": 14}
_VALID_PRIORITIES = set(_DUE_DAYS)


class ApprovalRequiredError(PermissionError):
    """Raised whenever create_ticket is attempted without a valid human approval record."""


def search_reviews_tool(
    conn: psycopg.Connection,
    *,
    query: str,
    embedding_provider: EmbeddingProvider,
    parent_asin: str | None = None,
    complaint_type: str | None = None,
    as_of_month: date | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top matching reviews with stable REV:<id> citations (respecting as_of_month)."""
    safe_k = max(1, min(int(top_k), 25))
    hits = search_similar_reviews(
        conn,
        query=query,
        embedding_provider=embedding_provider,
        parent_asin=parent_asin,
        complaint_type=complaint_type,
        as_of_month=as_of_month,
        prompt_version=PROMPT_VERSION,
        top_k=safe_k,
    )
    return [h.model_dump(mode="json") for h in hits]


def get_trend_tool(
    conn: psycopg.Connection,
    *,
    parent_asin: str,
    complaint_type: str | None = None,
    months: int = 12,
) -> dict[str, Any]:
    """Return recent monthly review volume, average rating, and tagged complaint metrics."""
    safe_months = max(1, min(int(months), 60))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT parent_asin, title, brand, upc
            FROM products
            WHERE parent_asin = %s
            """,
            (parent_asin,),
        )
        prod = cur.fetchone()
        if not prod:
            raise ValueError(f"Product not found: {parent_asin}")

        cur.execute(
            """
            SELECT review_month,
                   COUNT(*) AS total_reviews,
                   ROUND(AVG(rating)::numeric, 2)::float AS avg_rating,
                   COUNT(*) FILTER (WHERE rating <= 2.0) AS neg_1_2_count
            FROM reviews
            WHERE parent_asin = %s
            GROUP BY review_month
            ORDER BY review_month DESC
            LIMIT %s
            """,
            (parent_asin, safe_months),
        )
        monthly_reviews = list(reversed(cur.fetchall()))

        params: list[Any] = [parent_asin]
        type_clause = ""
        if complaint_type:
            type_clause = "AND complaint_type = %s"
            params.append(complaint_type)
        params.append(safe_months * 6)

        cur.execute(
            f"""
            SELECT period_month, complaint_type, complaint_count, total_reviews,
                   complaint_share, baseline_avg_count, relative_rise, share_delta
            FROM monthly_metrics
            WHERE parent_asin = %s
              {type_clause}
            ORDER BY period_month DESC, complaint_type ASC
            LIMIT %s
            """,
            params,
        )
        complaint_metrics = list(cur.fetchall())

    return {
        "product": dict(prod),
        "data_note": "Amazon sample data ends in September 2023. Imported reviews may be newer.",
        "monthly_reviews": [
            {**dict(r), "review_month": r["review_month"].isoformat()} for r in monthly_reviews
        ],
        "complaint_metrics": [
            {**dict(m), "period_month": m["period_month"].isoformat()} for m in complaint_metrics
        ],
    }


def compare_products_tool(
    conn: psycopg.Connection,
    *,
    parent_asins: list[str],
    complaint_type: str | None = None,
    prompt_version: str | None = PROMPT_VERSION,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Compare review stats, complaint tags (scoped by prompt/model), and verified FDA recalls."""
    cleaned = [a.strip() for a in parent_asins if a and a.strip()][:10]
    if not cleaned:
        return []

    clauses = ["r.parent_asin = %s"]
    if complaint_type:
        clauses.append("rt.complaint_type = %s")
    else:
        clauses.append("rt.complaint_type <> 'no_complaint'")
    if prompt_version:
        clauses.append("rt.prompt_version = %s")
    if model:
        clauses.append("rt.model = %s")

    results: list[dict[str, Any]] = []

    with conn.cursor() as cur:
        for asin in cleaned:
            cur.execute(
                "SELECT parent_asin, title, brand, upc, average_rating, selected_reviews, active_months "
                "FROM products WHERE parent_asin = %s",
                (asin,),
            )
            prod = cur.fetchone()
            if not prod:
                results.append({"parent_asin": asin, "found": False})
                continue

            params_tag: list[Any] = [asin]
            if complaint_type:
                params_tag.append(complaint_type)
            if prompt_version:
                params_tag.append(prompt_version)
            if model:
                params_tag.append(model)
            cur.execute(
                f"""
                SELECT COUNT(*) AS tagged_complaints
                FROM review_tags rt
                JOIN reviews r ON r.review_id = rt.review_id
                WHERE {" AND ".join(clauses)}
                """,
                params_tag,
            )
            tagged_complaints = int(cur.fetchone()["tagged_complaints"])

            cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE applies_to_product = TRUE) AS matched_recalls,
                    COUNT(*) FILTER (WHERE applies_to_product = FALSE) AS contextual_recalls
                FROM product_recall_links
                WHERE parent_asin = %s
                """,
                (asin,),
            )
            recall_counts = cur.fetchone()

            results.append(
                {
                    "found": True,
                    "parent_asin": prod["parent_asin"],
                    "title": prod["title"],
                    "brand": prod["brand"],
                    "has_upc": prod["upc"] is not None,
                    "average_rating": prod["average_rating"],
                    "selected_reviews": prod["selected_reviews"],
                    "active_months": prod["active_months"],
                    "complaint_filter": complaint_type or "all_non_empty_complaints",
                    "tagged_complaints": tagged_complaints,
                    "matched_fda_recalls": int(recall_counts["matched_recalls"]),
                    "contextual_fda_recalls": int(recall_counts["contextual_recalls"]),
                }
            )
    return results


def create_ticket_gated(
    conn: psycopg.Connection,
    *,
    approval_id: int | None,
) -> dict[str, Any]:
    """Create a ticket ONLY if a verified human 'approved' record exists in `approvals`.

    Title, body, priority, and citations come from the stored recommendation the human
    approved. Callers cannot supply or change them.

    Raises ApprovalRequiredError in code if:
    - approval_id is missing, invalid, or does not exist
    - decision is not 'approved' (e.g. 'rejected' or 'needs_evidence')
    - decision_source is not 'human_ui'
    - decided_by is blank or matches a non-human/agent identity
    """
    if not isinstance(approval_id, int) or isinstance(approval_id, bool) or approval_id <= 0:
        raise ApprovalRequiredError(
            "create_ticket blocked: a valid positive human approval_id is required."
        )

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT a.approval_id, a.investigation_id, a.alert_id, a.decision,
                   a.decided_by, a.decision_source, i.parent_asin, i.recommendation_json
            FROM approvals a
            JOIN investigations i ON i.investigation_id = a.investigation_id
            WHERE a.approval_id = %s
            """,
            (approval_id,),
        )
        approval = cur.fetchone()

        if approval is None:
            raise ApprovalRequiredError(
                f"create_ticket blocked: approval_id={approval_id} does not exist."
            )

        if approval["decision"] != "approved":
            raise ApprovalRequiredError(
                f"create_ticket blocked: approval_id={approval_id} has decision="
                f"{approval['decision']!r} (must be 'approved')."
            )

        if approval["decision_source"] != "human_ui":
            raise ApprovalRequiredError(
                f"create_ticket blocked: approval_id={approval_id} has invalid "
                f"decision_source={approval['decision_source']!r} (must be 'human_ui')."
            )

        decider = (approval["decided_by"] or "").strip().lower()
        if decider in _DISALLOWED_APPROVERS:
            raise ApprovalRequiredError(
                f"create_ticket blocked: decided_by={approval['decided_by']!r} is not a valid human reviewer."
            )

        # Decisions take this same lock, so none can land between the check and the insert
        cur.execute("SELECT lock_investigation(%s)", (approval["investigation_id"],))

        # Concurrency/state guard: verify this approval is still the LATEST decision
        cur.execute(
            """
            SELECT approval_id, decision
            FROM approvals
            WHERE investigation_id = %s
            ORDER BY approval_id DESC
            LIMIT 1
            """,
            (approval["investigation_id"],),
        )
        latest = cur.fetchone()
        if latest is not None and int(latest["approval_id"]) != approval_id:
            raise ApprovalRequiredError(
                f"create_ticket blocked: approval_id={approval_id} was superseded by "
                f"newer decision approval_id={latest['approval_id']} ({latest['decision']!r})."
            )

        rec = approval["recommendation_json"] or {}
        title = str(rec.get("headline") or "").strip() or f"Action for {approval['parent_asin']}"
        body = (
            str(rec.get("recommended_action") or "").strip()
            or "Follow up on investigation findings."
        )
        priority = str(rec.get("urgency") or "medium").strip().lower()
        if priority not in _VALID_PRIORITIES:
            raise ValueError(
                f"Invalid priority {priority!r}; expected one of {sorted(_VALID_PRIORITIES)}"
            )

        # Validate any cited_sources exist in the database (zero fabricated citation IDs)
        clean_sources = list(dict.fromkeys(rec.get("cited_sources") or []))
        bad_sources: list[str] = []
        for sid in clean_sources:
            if not isinstance(sid, str):
                bad_sources.append(str(sid))
                continue
            if sid.startswith("REV:") and sid[4:].isdigit():
                cur.execute("SELECT 1 FROM reviews WHERE review_id = %s", (int(sid[4:]),))
                if cur.fetchone() is None:
                    bad_sources.append(sid)
            elif sid.startswith("FDA:") and sid[4:]:
                cur.execute("SELECT 1 FROM fda_recalls WHERE recall_number = %s", (sid[4:],))
                if cur.fetchone() is None:
                    bad_sources.append(sid)
            else:
                bad_sources.append(sid)
        if bad_sources:
            raise ValueError(f"Unknown or malformed cited_sources: {bad_sources}")

        # Idempotency check: one investigation -> at most one ticket
        cur.execute(
            "SELECT ticket_id, approval_id, investigation_id, parent_asin, title, priority, status, created_at "
            "FROM tickets WHERE investigation_id = %s",
            (approval["investigation_id"],),
        )
        existing = cur.fetchone()
        if existing is not None:
            return {
                **dict(existing),
                "created_at": existing["created_at"].isoformat(),
                "already_existed": True,
            }

        cur.execute(
            """
            INSERT INTO tickets (
                approval_id, investigation_id, parent_asin,
                title, body, priority, status, cited_sources, owner_team, due_date
            ) VALUES (%s, %s, %s, %s, %s, %s, 'open', %s, %s, %s)
            RETURNING ticket_id, approval_id, investigation_id, parent_asin, title, priority, status, created_at
            """,
            (
                approval_id,
                approval["investigation_id"],
                approval["parent_asin"],
                title,
                body,
                priority,
                Jsonb(clean_sources),
                str(rec.get("owner_team") or "").strip()[:100] or None,
                datetime.now(UTC).date() + timedelta(days=_DUE_DAYS[priority]),
            ),
        )
        ticket = cur.fetchone()

        if approval["alert_id"] is not None:
            cur.execute(
                "UPDATE alerts SET status = 'ticket_created' WHERE alert_id = %s",
                (approval["alert_id"],),
            )

    conn.commit()
    return {
        **dict(ticket),
        "created_at": ticket["created_at"].isoformat(),
        "already_existed": False,
    }
