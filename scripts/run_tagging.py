"""CLI entrypoint for Phase 2 LLM complaint tagging with mandatory cost estimation."""

from __future__ import annotations

import argparse
from datetime import date

from cva.config import get_settings
from cva.db import apply_schema, get_conn
from cva.providers.factory import get_llm_provider
from cva.tagging.estimator import estimate_tagging_cost
from cva.tagging.pipeline import PROMPT_VERSION, fetch_untagged_reviews, tag_reviews


def _parse_date(val: str | None) -> date | None:
    return date.fromisoformat(val) if val else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 LLM complaint tagging.")
    parser.add_argument("--min-date", type=str, default=None, help="Filter review_month >= YYYY-MM-DD")
    parser.add_argument("--max-date", type=str, default=None, help="Filter review_month <= YYYY-MM-DD")
    parser.add_argument("--max-rating", type=float, default=None, help="Filter rating <= N (e.g. 3.0)")
    parser.add_argument("--limit", type=int, default=None, help="Max untagged reviews to process")
    parser.add_argument("--batch-size", type=int, default=20, help="Reviews per LLM API call")
    parser.add_argument("--min-interval", type=float, default=0.0, help="Min seconds between API calls")
    parser.add_argument("--estimate-only", action="store_true", help="Print cost estimate and exit")
    parser.add_argument("--yes", action="store_true", help="Confirm executing >200 reviews after estimate")
    args = parser.parse_args()

    settings = get_settings()
    with get_conn(settings) as conn:
        apply_schema(conn)
        reviews = fetch_untagged_reviews(
            conn,
            model=settings.llm_model,
            prompt_version=PROMPT_VERSION,
            min_date=_parse_date(args.min_date),
            max_date=_parse_date(args.max_date),
            max_rating=args.max_rating,
            limit=args.limit,
        )

        char_lengths = [len(r["title"] or "") + len(r["text"] or "") for r in reviews]
        est = estimate_tagging_cost(
            char_lengths,
            model=settings.llm_model,
            provider=settings.llm_provider,
            batch_size=args.batch_size,
        )

        print("=== TAGGING COST ESTIMATE ===")
        print(f"Provider / Model       : {settings.llm_provider} / {est.model}")
        print(f"Untagged reviews       : {est.review_count:,}")
        print(f"Batch size / Requests  : {est.batch_size} / {est.num_requests:,}")
        print(f"Est. input tokens      : {est.est_input_tokens:,}")
        print(f"Est. output tokens     : {est.est_output_tokens:,}")
        print(f"Est. paid cost (USD)   : ${est.est_paid_cost_usd:.4f}")
        print(f"Pricing note           : {est.pricing_note}")
        print(f"Est. runtime @ 10 RPM  : {est.est_minutes_at_10rpm:.1f} min")

        if args.estimate_only or not reviews:
            return

        if len(reviews) > 200 and not args.yes:
            print("\nRefusing to run >200 reviews without --yes after reviewing the estimate above.")
            return

        provider = get_llm_provider(settings, min_interval_seconds=args.min_interval)
        print(f"\nRunning tagging with {provider.name}/{provider.model}...", flush=True)
        summary = tag_reviews(
            conn,
            reviews,
            provider,
            batch_size=args.batch_size,
            prompt_version=PROMPT_VERSION,
        )

        print("\n=== TAGGING SUMMARY ===")
        print(f"Reviews selected       : {summary.reviews_selected:,}")
        print(f"Batches total          : {summary.batches_total}")
        print(f"Cache hits             : {summary.cache_hits}")
        print(f"API calls made         : {summary.api_calls}")
        print(f"Tags saved             : {summary.tags_saved:,}")
        print(f"Quotes verified        : {summary.quotes_verified:,}")
        print(f"Quotes rejected        : {summary.quotes_rejected:,}")
        print(f"Missing IDs            : {summary.missing_ids_total}")
        print(f"Unexpected IDs blocked : {summary.unexpected_ids_total}")
        print(f"Injection signals seen : {summary.injection_signals_seen}")
        print(f"Actual input tokens    : {summary.input_tokens:,}")
        print(f"Actual output tokens   : {summary.output_tokens:,}")


if __name__ == "__main__":
    main()
