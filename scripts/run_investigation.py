"""CLI: Run a LangGraph investigation on real DB evidence for a product."""

from __future__ import annotations

import argparse
from datetime import date

from cva.agents.graph import build_investigation_graph
from cva.agents.store import save_investigation
from cva.config import get_settings
from cva.db import get_conn
from cva.detection.engine import SAFETY_TYPE
from cva.providers.metering import metered_embedding, metered_llm
from cva.rag.retriever import retrieve_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Investigate one product with AI.")
    parser.add_argument("--asin", type=str, required=True, help="parent_asin to investigate")
    parser.add_argument("--complaint-type", type=str, default="expired_stale")
    parser.add_argument("--query", type=str, required=True, help="Semantic query for pgvector")
    parser.add_argument("--period-month", type=str, default=None, help="Optional YYYY-MM-01")
    parser.add_argument("--min-reviews", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    settings = get_settings().as_role("worker")
    period_month = date.fromisoformat(args.period_month) if args.period_month else None

    with get_conn(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT parent_asin, title, brand FROM products WHERE parent_asin = %s",
                (args.asin,),
            )
            prod = cur.fetchone()
        if not prod:
            raise ValueError(f"Product not found: {args.asin}")

        emb = metered_embedding(settings, "investigation_cli")
        bundle = retrieve_evidence(
            conn,
            parent_asin=args.asin,
            query=args.query,
            embedding_provider=emb,
            as_of_month=period_month,
            since_month=period_month,
            top_k=6,
        )
        print(
            f"Evidence retrieved: reviews={len(bundle.reviews)} "
            f"matched_recalls={len(bundle.matched_recalls)} "
            f"contextual_recalls={len(bundle.contextual_recalls)}"
        )

        llm = metered_llm(settings, "investigation_cli")
        app = build_investigation_graph(llm)
        result = app.invoke(
            {
                "product_title": prod["title"],
                "product_brand": prod["brand"],
                "complaint_type": args.complaint_type,
                "period_month": period_month.isoformat() if period_month else None,
                "bundle": bundle,
                "min_reviews": args.min_reviews,
                "safety_alert": args.complaint_type == SAFETY_TYPE,
                "max_retries": args.max_retries,
                "retries_used": 0,
                "steps_used": 0,
                "trace": [],
            }
        )
        inv_id = save_investigation(
            conn,
            parent_asin=args.asin,
            complaint_type=args.complaint_type,
            period_month=period_month,
            state=result,
        )

    print(f"\n=== INVESTIGATION #{inv_id} ===")
    print(f"Steps used      : {result['steps_used']} | Retries used: {result['retries_used']}")
    print(f"Checks verdict  : {result['checker_output']['verdict']}")
    print(f"Code issues     : {result['checker_output']['issues']}")
    print(f"Outcome         : {result['writer_output']['outcome']}")
    print(f"Headline        : {result['writer_output']['headline']}")
    print(f"Action          : {result['writer_output']['recommended_action']}")
    print(f"Owner / Urgency : {result['writer_output']['owner_team']} / {result['writer_output']['urgency']}")
    print(f"Cited sources   : {result['writer_output']['cited_sources']}")
    print(f"Caveats         : {result['writer_output']['caveats']}")


if __name__ == "__main__":
    main()
