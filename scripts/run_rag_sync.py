"""CLI: Embed tagged reviews into pgvector and sync openFDA enforcement records."""

from __future__ import annotations

import argparse

from cva.config import get_settings
from cva.db import get_conn
from cva.providers.metering import metered_embedding
from cva.rag.embeddings import embed_and_store_reviews, fetch_unembedded_reviews
from cva.rag.openfda import fetch_openfda_recalls, upsert_recalls_and_links
from cva.rag.retriever import search_similar_reviews


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed reviews and sync openFDA records.")
    parser.add_argument("--embed-tagged", action="store_true", help="Embed tagged reviews lacking vectors")
    parser.add_argument("--embed-limit", type=int, default=50, help="Max reviews to embed in this run")
    parser.add_argument("--batch-size", type=int, default=50, help="Texts per embedding API call")
    parser.add_argument("--sync-fda", action="store_true", help="Fetch live openFDA recalls for products")
    parser.add_argument("--fda-products", type=int, default=10, help="Number of products to query on openFDA")
    parser.add_argument("--no-fda-key", action="store_true", help="Use openFDA anonymous public tier")
    parser.add_argument("--query", type=str, default=None, help="Optional semantic search test query")
    args = parser.parse_args()

    settings = get_settings().as_role("worker")
    with get_conn(settings) as conn:

        if args.embed_tagged:
            provider = metered_embedding(settings, "embedding")
            reviews = fetch_unembedded_reviews(
                conn,
                model=provider.model,
                tagged_only=True,
                limit=args.embed_limit,
            )
            print(f"Embedding {len(reviews)} tagged reviews with {provider.name}/{provider.model} (dim={provider.dimensions})...", flush=True)
            summ = embed_and_store_reviews(conn, reviews, provider, batch_size=args.batch_size)
            print(f"  api_batches={summ.api_batches}, vectors_saved={summ.vectors_saved}")

        if args.sync_fda:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT parent_asin, title, brand, upc
                    FROM products
                    ORDER BY (upc IS NOT NULL) DESC, selected_reviews DESC
                    LIMIT %s
                    """,
                    (args.fda_products,),
                )
                products = list(cur.fetchall())

            total_fetched = 0
            total_matched = 0
            total_contextual = 0
            for p in products:
                brand = p["brand"] or ""
                if not brand:
                    continue
                # Simplify long legal brand names slightly for openFDA search recall
                query_term = brand.split(",")[0].strip()
                recalls = fetch_openfda_recalls(
                    query_term,
                    api_key="" if args.no_fda_key else settings.openfda_api_key,
                )
                links = upsert_recalls_and_links(
                    conn,
                    parent_asin=p["parent_asin"],
                    product_title=p["title"],
                    product_brand=p["brand"],
                    product_upc=p["upc"],
                    recalls=recalls,
                )
                conn.execute(
                    "UPDATE products SET recalls_checked_at = NOW() WHERE parent_asin = %s",
                    (p["parent_asin"],),
                )
                conn.commit()
                matched = [m for m in links if m.applies_to_product]
                contextual = [m for m in links if not m.applies_to_product]
                total_fetched += len(recalls)
                total_matched += len(matched)
                total_contextual += len(contextual)
                print(
                    f"  [openFDA] {p['parent_asin']} ({query_term}): "
                    f"fetched={len(recalls)} matched={len(matched)} contextual={len(contextual)}",
                    flush=True,
                )
            print(
                f"openFDA sync done: fetched={total_fetched}, "
                f"matched={total_matched}, contextual_only={total_contextual}"
            )

        if args.query:
            provider = metered_embedding(settings, "embedding")
            hits = search_similar_reviews(
                conn,
                query=args.query,
                embedding_provider=provider,
                top_k=5,
            )
            print(f"\n=== TOP SEMANTIC HITS FOR: {args.query!r} ===")
            for h in hits:
                quote_preview = (h.exact_quote or h.text)[:70]
                print(f"  {h.source_id:<11} sim={h.similarity:.4f} type={h.complaint_type!s:<18} quote={quote_preview!r}")


if __name__ == "__main__":
    main()
