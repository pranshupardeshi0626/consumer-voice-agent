"""Batched, idempotent review embedding pipeline storing vectors in pgvector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import psycopg

from cva.providers.base import EmbeddingProvider


@dataclass
class EmbeddingSummary:
    reviews_selected: int = 0
    api_batches: int = 0
    vectors_saved: int = 0


def format_vector_literal(vec: list[float]) -> str:
    """Format a float list as a PostgreSQL pgvector literal."""
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"


def fetch_unembedded_reviews(
    conn: psycopg.Connection,
    *,
    model: str,
    tagged_only: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch reviews lacking embeddings for `model` (defaults to tagged reviews to control cost)."""
    join_sql = (
        "INNER JOIN (SELECT DISTINCT review_id FROM review_tags) rt ON rt.review_id = r.review_id"
        if tagged_only
        else ""
    )
    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
    sql = f"""
        SELECT r.review_id, r.title, r.text
        FROM reviews r
        {join_sql}
        LEFT JOIN review_embeddings e
          ON e.review_id = r.review_id
         AND e.model = %s
        WHERE e.review_id IS NULL
        ORDER BY r.review_id ASC
        {limit_sql}
    """
    with conn.cursor() as cur:
        cur.execute(sql, (model,))
        return list(cur.fetchall())


def embed_and_store_reviews(
    conn: psycopg.Connection,
    reviews: list[dict[str, Any]],
    provider: EmbeddingProvider,
    *,
    batch_size: int = 50,
) -> EmbeddingSummary:
    """Embed review title+text in batches and store into review_embeddings idempotently."""
    summary = EmbeddingSummary(reviews_selected=len(reviews))
    if not reviews:
        return summary

    for start in range(0, len(reviews), batch_size):
        batch = reviews[start : start + batch_size]
        texts = [f"{r['title'] or ''}\n{r['text'] or ''}".strip() for r in batch]
        vectors = provider.embed_texts(texts)
        summary.api_batches += 1

        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Embedding count mismatch: sent {len(batch)} texts, got {len(vectors)} vectors"
            )

        with conn.cursor() as cur:
            for r, vec in zip(batch, vectors, strict=True):
                if len(vec) != provider.dimensions:
                    raise RuntimeError(
                        f"Embedding dimension mismatch: expected {provider.dimensions}, got {len(vec)}"
                    )
                cur.execute(
                    """
                    INSERT INTO review_embeddings (review_id, provider, model, dimensions, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    ON CONFLICT (review_id, model) DO NOTHING
                    """,
                    (
                        r["review_id"],
                        provider.name,
                        provider.model,
                        provider.dimensions,
                        format_vector_literal(vec),
                    ),
                )
                if cur.rowcount == 1:
                    summary.vectors_saved += 1
        conn.commit()

    return summary
