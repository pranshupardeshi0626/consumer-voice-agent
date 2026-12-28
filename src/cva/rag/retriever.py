"""Evidence retriever combining pgvector review search and strictly-matched openFDA records.

Every returned item carries a stable citation source_id:
- Reviews:  REV:<review_id>
- Recalls:  FDA:<recall_number>
Matched and contextual-only recalls are ALWAYS separated so agents never conflate them.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import psycopg
from pydantic import BaseModel, Field

from cva.providers.base import EmbeddingProvider
from cva.rag.embeddings import format_vector_literal


class ReviewEvidence(BaseModel):
    source_id: str  # e.g. "REV:148603"
    review_id: int
    parent_asin: str
    review_month: date
    rating: float
    title: str
    text: str
    complaint_type: str | None = None
    severity: str | None = None
    exact_quote: str | None = None
    quote_verified: bool | None = None
    similarity: float
    photo_notes: list[str] = Field(default_factory=list)


class RecallEvidence(BaseModel):
    source_id: str  # e.g. "FDA:F-0123-2023"
    recall_number: str
    classification: str | None = None
    status: str | None = None
    recalling_firm: str | None = None
    product_description: str | None = None
    reason_for_recall: str | None = None
    recall_initiation_date: date | None = None
    match_level: str
    applies_to_product: bool
    match_reason: str


class EvidenceBundle(BaseModel):
    parent_asin: str
    query: str
    reviews: list[ReviewEvidence] = Field(default_factory=list)
    matched_recalls: list[RecallEvidence] = Field(default_factory=list)
    contextual_recalls: list[RecallEvidence] = Field(default_factory=list)
    recalls_checked: bool = True

    @property
    def valid_source_ids(self) -> set[str]:
        ids = {r.source_id for r in self.reviews}
        ids.update(rec.source_id for rec in self.matched_recalls)
        ids.update(rec.source_id for rec in self.contextual_recalls)
        return ids


def search_similar_reviews(
    conn: psycopg.Connection,
    *,
    query: str,
    embedding_provider: EmbeddingProvider,
    parent_asin: str | None = None,
    complaint_type: str | None = None,
    as_of_month: date | None = None,
    since_month: date | None = None,
    prompt_version: str | None = None,
    tag_model: str | None = None,
    top_k: int = 8,
) -> list[ReviewEvidence]:
    """Semantic cosine-similarity search over pgvector review_embeddings."""
    q_vec = embedding_provider.embed_texts([query])[0]
    vec_lit = format_vector_literal(q_vec)

    tag_join_parts = ["t.review_id = r.review_id"]
    params: list[Any] = [vec_lit]
    if prompt_version is not None:
        tag_join_parts.append("t.prompt_version = %s")
        params.append(prompt_version)
    if tag_model is not None:
        tag_join_parts.append("t.model = %s")
        params.append(tag_model)

    clauses = ["e.model = %s"]
    params.append(embedding_provider.model)

    if parent_asin is not None:
        clauses.append("r.parent_asin = %s")
        params.append(parent_asin)
    if complaint_type is not None:
        clauses.append("t.complaint_type = %s")
        params.append(complaint_type)
    if as_of_month is not None:
        clauses.append("r.review_month <= %s")
        params.append(as_of_month)
    if since_month is not None:
        clauses.append("r.review_month >= %s")
        params.append(since_month)

    params.append(vec_lit)
    params.append(top_k)

    sql = f"""
        SELECT
            r.review_id, r.parent_asin, r.review_month, r.rating, r.title, r.text,
            t.complaint_type, t.severity, t.exact_quote, t.quote_verified,
            1 - (e.embedding <=> %s::vector) AS similarity
        FROM review_embeddings e
        JOIN reviews r ON r.review_id = e.review_id
        LEFT JOIN review_tags t
          ON {" AND ".join(tag_join_parts)}
        WHERE {" AND ".join(clauses)}
        ORDER BY e.embedding <=> %s::vector ASC
        LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = list(cur.fetchall())

    results: list[ReviewEvidence] = []
    seen: set[int] = set()
    for row in rows:
        rid = int(row["review_id"])
        if rid in seen:
            continue
        seen.add(rid)
        results.append(
            ReviewEvidence(
                source_id=f"REV:{rid}",
                review_id=rid,
                parent_asin=row["parent_asin"],
                review_month=row["review_month"],
                rating=float(row["rating"]),
                title=row["title"],
                text=row["text"],
                complaint_type=row["complaint_type"],
                severity=row["severity"],
                exact_quote=row["exact_quote"],
                quote_verified=row["quote_verified"],
                similarity=round(float(row["similarity"]), 4),
            )
        )
    return results


def get_product_recalls(
    conn: psycopg.Connection,
    *,
    parent_asin: str,
    as_of_date: date | None = None,
) -> tuple[list[RecallEvidence], list[RecallEvidence]]:
    """Return (matched_recalls, contextual_only_recalls) strictly separated."""
    date_clause = "AND (f.recall_initiation_date IS NULL OR f.recall_initiation_date <= %s)" if as_of_date else ""
    params: list[Any] = [parent_asin]
    if as_of_date:
        params.append(as_of_date)

    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT f.recall_number, f.classification, f.status, f.recalling_firm,
                   f.product_description, f.reason_for_recall, f.recall_initiation_date,
                   l.match_level, l.applies_to_product, l.match_reason
            FROM product_recall_links l
            JOIN fda_recalls f ON f.recall_number = l.recall_number
            WHERE l.parent_asin = %s
              {date_clause}
            ORDER BY l.applies_to_product DESC, f.recall_initiation_date DESC NULLS LAST
            """,
            params,
        )
        rows = list(cur.fetchall())

    matched: list[RecallEvidence] = []
    contextual: list[RecallEvidence] = []
    for row in rows:
        ev = RecallEvidence(
            source_id=f"FDA:{row['recall_number']}",
            recall_number=row["recall_number"],
            classification=row["classification"],
            status=row["status"],
            recalling_firm=row["recalling_firm"],
            product_description=row["product_description"],
            reason_for_recall=row["reason_for_recall"],
            recall_initiation_date=row["recall_initiation_date"],
            match_level=row["match_level"],
            applies_to_product=bool(row["applies_to_product"]),
            match_reason=row["match_reason"],
        )
        if ev.applies_to_product:
            matched.append(ev)
        else:
            contextual.append(ev)
    return matched, contextual


def retrieve_evidence(
    conn: psycopg.Connection,
    *,
    parent_asin: str,
    query: str,
    embedding_provider: EmbeddingProvider,
    complaint_type: str | None = None,
    as_of_month: date | None = None,
    since_month: date | None = None,
    prompt_version: str | None = None,
    tag_model: str | None = None,
    top_k: int = 8,
) -> EvidenceBundle:
    """Gather cited pgvector reviews + strictly-separated FDA recall links.

    Reviews are limited to since_month..as_of_month. Recalls count through the end of as_of_month.
    """
    recall_cutoff = (
        (as_of_month.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        if as_of_month
        else None
    )
    reviews = search_similar_reviews(
        conn,
        query=query,
        embedding_provider=embedding_provider,
        parent_asin=parent_asin,
        complaint_type=complaint_type,
        as_of_month=as_of_month,
        since_month=since_month,
        prompt_version=prompt_version,
        tag_model=tag_model,
        top_k=top_k,
    )
    matched, contextual = get_product_recalls(
        conn,
        parent_asin=parent_asin,
        as_of_date=recall_cutoff,
    )
    checked = conn.execute(
        "SELECT recalls_checked_at IS NOT NULL AS ok FROM products WHERE parent_asin = %s",
        (parent_asin,),
    ).fetchone()
    return EvidenceBundle(
        recalls_checked=bool(checked and checked["ok"]),
        parent_asin=parent_asin,
        query=query,
        reviews=reviews,
        matched_recalls=matched,
        contextual_recalls=contextual,
    )
