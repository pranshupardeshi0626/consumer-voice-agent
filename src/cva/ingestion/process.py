"""Worker step that turns imported reviews into alerts: tag, embed, check recalls, detect."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

import psycopg

from cva.config import Settings
from cva.db import get_conn
from cva.detection.engine import TAGGING_MAX_RATING, DetectionConfig, run_detection, shift_month
from cva.logging_utils import get_json_logger
from cva.providers.base import (
    EmbeddingProvider,
    EmptyReplyError,
    LLMProvider,
    ProviderError,
    RateLimitError,
)
from cva.providers.metering import BudgetExceededError, metered_embedding, metered_llm
from cva.rag.embeddings import embed_and_store_reviews
from cva.rag.openfda import fetch_openfda_recalls, upsert_recalls_and_links
from cva.tagging.pipeline import PROMPT_VERSION, tag_reviews

TAG_BATCH_SIZE = 20
MAX_TAG_ATTEMPTS = 3
OUTAGE_AFTER_FAILURES = 3
RECALL_REFRESH_DAYS = 7

logger = get_json_logger("cva.worker")


def _next_untagged(conn: psycopg.Connection, model: str) -> list[dict[str, Any]]:
    return conn.execute(
        """
        SELECT r.review_id, r.rating, r.title, r.text FROM reviews r
        WHERE r.import_batch_id IS NOT NULL AND r.rating <= %s AND r.tag_attempts < %s
          AND NOT EXISTS (SELECT 1 FROM review_tags t WHERE t.review_id = r.review_id
                          AND t.prompt_version = %s AND t.model = %s)
        ORDER BY r.review_id LIMIT %s
        """,
        (TAGGING_MAX_RATING, MAX_TAG_ATTEMPTS, PROMPT_VERSION, model, TAG_BATCH_SIZE),
    ).fetchall()


def _add_attempts(conn: psycopg.Connection, rows: list[dict[str, Any]], count: int) -> None:
    conn.execute(
        "UPDATE reviews SET tag_attempts = tag_attempts + %s WHERE review_id = ANY(%s)",
        (count, [r["review_id"] for r in rows]),
    )
    conn.commit()


def _tag(conn: psycopg.Connection, rows: list[dict[str, Any]], llm: LLMProvider) -> None:
    try:
        tag_reviews(conn, rows, llm, batch_size=TAG_BATCH_SIZE)
    except (RateLimitError, BudgetExceededError):
        conn.rollback()
        raise  # Wait. Not the reviews' fault
    except Exception as exc:
        conn.rollback()
        logger.error("tagging_failed", extra={"structured": {"error": type(exc).__name__}})
        if len(rows) > 1:
            _tag_one_by_one(conn, rows, llm)
            return
        if isinstance(exc, ProviderError) and not isinstance(exc, EmptyReplyError):
            raise  # Probably an outage
    _add_attempts(conn, rows, 1)


def _tag_one_by_one(conn: psycopg.Connection, rows: list[dict[str, Any]], llm: LLMProvider) -> None:
    """Find the reviews that broke a batch and give up on those only."""
    bad: list[dict[str, Any]] = []
    tagged = 0
    unsure: list[dict[str, Any]] = []  # The AI service failed: a bad review, or an outage?
    outage: ProviderError | None = None
    try:
        for row in rows:
            try:
                tag_reviews(conn, [row], llm, batch_size=1)
            except (RateLimitError, BudgetExceededError):
                raise
            except EmptyReplyError:
                conn.rollback()
                bad.append(row)
            except ProviderError as exc:
                conn.rollback()
                unsure.append(row)
                outage = exc
                if len(unsure) >= OUTAGE_AFTER_FAILURES:
                    break
            except Exception:  # noqa: BLE001 - unusable reply for this review
                conn.rollback()
                bad.append(row)
            else:
                _add_attempts(conn, [row], 1)
                tagged += 1
                bad += unsure  # The service works, so those reviews were the problem
                unsure = []
    finally:
        conn.rollback()
        _add_attempts(conn, bad, MAX_TAG_ATTEMPTS)
    if outage and not tagged and not bad:
        raise outage


def _embed(
    conn: psycopg.Connection,
    settings: Settings,
    factory: Callable[[Settings, str], EmbeddingProvider],
) -> None:
    rows = conn.execute(
        """
        SELECT r.review_id, r.title, r.text FROM reviews r
        WHERE r.import_batch_id IS NOT NULL
          AND EXISTS (SELECT 1 FROM review_tags t WHERE t.review_id = r.review_id)
          AND NOT EXISTS (SELECT 1 FROM review_embeddings e
                          WHERE e.review_id = r.review_id AND e.model = %s)
        ORDER BY r.review_id
        """,
        (settings.embedding_model,),
    ).fetchall()
    if rows:  # Imports with nothing to embed must not depend on the AI service
        embed_and_store_reviews(conn, rows, factory(settings, "embedding"))


def _check_recalls(conn: psycopg.Connection, products: list[str], api_key: str) -> None:
    rows = conn.execute(
        "SELECT parent_asin, title, brand, upc FROM products WHERE parent_asin = ANY(%s)"
        " AND brand IS NOT NULL AND (recalls_checked_at IS NULL"
        " OR recalls_checked_at < NOW() - make_interval(days => %s))",
        (products, RECALL_REFRESH_DAYS),
    ).fetchall()
    conn.commit()
    for p in rows:
        try:
            recalls = fetch_openfda_recalls(p["brand"].split(",")[0].strip(), api_key=api_key)
        except RuntimeError as exc:
            # Left unchecked, so investigations say "unknown" instead of "no recalls"
            logger.warning("recall_check_failed", extra={"structured": {"error": str(exc)}})
            continue
        upsert_recalls_and_links(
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


def _refresh_product_stats(conn: psycopg.Connection, products: list[str]) -> None:
    conn.execute(
        """
        UPDATE products p SET selected_reviews = s.n, active_months = s.months,
               first_review_at = s.first_at, last_review_at = s.last_at,
               average_rating = CASE WHEN s.only_imported THEN s.avg_rating
                                     ELSE p.average_rating END
        FROM (SELECT parent_asin, count(*) AS n, count(DISTINCT review_month) AS months,
                     min(review_at) AS first_at, max(review_at) AS last_at,
                     avg(rating) AS avg_rating, bool_and(import_batch_id IS NOT NULL) AS only_imported
              FROM reviews WHERE parent_asin = ANY(%s) GROUP BY parent_asin) s
        WHERE p.parent_asin = s.parent_asin
        """,
        (products,),
    )
    conn.commit()


def _detect(conn: psycopg.Connection, settings: Settings, batches: list[int]) -> int:
    """Re-check changed months, plus the later months that use them as a baseline."""
    changed = conn.execute(
        "SELECT DISTINCT parent_asin, review_month FROM reviews WHERE import_batch_id = ANY(%s)",
        (batches,),
    ).fetchall()
    config = DetectionConfig.from_settings(settings)
    this_month = datetime.now(UTC).date().replace(day=1)
    targets: dict[date, set[str]] = {}
    for row in changed:
        for k in range(config.baseline_months + 1):
            month = shift_month(row["review_month"], k)
            if month <= this_month:
                targets.setdefault(month, set()).add(row["parent_asin"])
    added = 0
    for month, products in sorted(targets.items()):
        summary, _ = run_detection(
            conn,
            config=config,
            model=settings.llm_model,
            as_of_month=month,
            target_month=month,
            products=products,
        )
        added += summary.alerts_inserted
    return added


def process_imports(
    settings: Settings,
    *,
    llm_factory: Callable[[Settings, str], LLMProvider] = metered_llm,
    embedding_factory: Callable[[Settings, str], EmbeddingProvider] = metered_embedding,
) -> bool:
    """Do one small step, so investigations never wait long. Returns True if more work remains."""
    with get_conn(settings) as conn:
        # Released when this connection closes
        locked = conn.execute(
            "SELECT pg_try_advisory_lock(hashtext('process_imports')) AS ok"
        ).fetchone()["ok"]
        if not locked:
            return False
        batches = [
            r["batch_id"]
            for r in conn.execute(
                "SELECT batch_id FROM import_batches WHERE processed_at IS NULL ORDER BY batch_id"
            )
        ]
        if not batches:
            return False

        rows = _next_untagged(conn, settings.llm_model)
        conn.commit()
        if rows:
            _tag(conn, rows, llm_factory(settings, "tagging"))
            return True

        products = [
            r["parent_asin"]
            for r in conn.execute(
                "SELECT DISTINCT parent_asin FROM reviews WHERE import_batch_id = ANY(%s)",
                (batches,),
            )
        ]
        _embed(conn, settings, embedding_factory)
        _check_recalls(conn, products, settings.openfda_api_key)
        _refresh_product_stats(conn, products)
        added = _detect(conn, settings, batches)
        conn.execute(
            "UPDATE import_batches SET processed_at = NOW() WHERE batch_id = ANY(%s)", (batches,)
        )
        conn.commit()
        logger.info(
            "imports_processed", extra={"structured": {"batches": batches, "new_alerts": added}}
        )
        return False
