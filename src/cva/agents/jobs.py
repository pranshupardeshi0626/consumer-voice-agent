"""PostgreSQL-backed queue that runs alert investigations outside web requests.

A worker holds a short lease and renews it while working. If the worker dies, the lease expires
and another worker retries the job. Results save only if the lease is still held.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg

from cva.agents.graph import build_investigation_graph
from cva.agents.photos import add_photo_evidence
from cva.agents.store import save_investigation
from cva.config import Settings
from cva.db import get_conn
from cva.detection.engine import SAFETY_TYPE
from cva.logging_utils import get_json_logger
from cva.providers.base import EmbeddingProvider, LLMProvider, ProviderError, RateLimitError
from cva.providers.metering import BudgetExceededError, metered_embedding, metered_llm
from cva.rag.retriever import retrieve_evidence
from cva.tagging.pipeline import PROMPT_VERSION

LEASE_SECONDS = 120
HEARTBEAT_SECONDS = 30
RETRY_DELAY_SECONDS = 60
WEAK_SIGNAL_P = 0.05  # At or above this, a spike may be chance

logger = get_json_logger("cva.worker")
Job = dict[str, Any]
ProviderFactory = Callable[[Settings, int], tuple[EmbeddingProvider, LLMProvider]]


class LeaseLostError(RuntimeError):
    """Another worker took over this job, so this result must be discarded."""


def enqueue_investigation(
    conn: psycopg.Connection, *, alert_id: int, requested_by: str
) -> tuple[Job, bool]:
    """Queue an investigation, or return the one already active. Returns (job, created)."""
    for _ in range(3):
        row = conn.execute(
            "INSERT INTO investigation_jobs (alert_id, requested_by) VALUES (%s, %s)"
            " ON CONFLICT (alert_id) WHERE status IN ('queued', 'running') DO NOTHING RETURNING *",
            (alert_id, requested_by),
        ).fetchone()
        if row:
            return row, True
        row = conn.execute(
            "SELECT * FROM investigation_jobs WHERE alert_id = %s"
            " AND status IN ('queued', 'running')",
            (alert_id,),
        ).fetchone()
        if row:
            return row, False
        # The active job finished between the two statements, so try again
    raise RuntimeError(f"Could not queue an investigation for alert {alert_id}")


def claim_job(conn: psycopg.Connection, worker_id: str) -> Job | None:
    """Take the next queued job, or one whose worker stopped responding."""
    conn.execute(
        "UPDATE investigation_jobs SET status = 'failed', finished_at = NOW(),"
        " error_message = 'The worker stopped before finishing.'"
        " WHERE status = 'running' AND lease_expires_at < NOW() AND attempts >= max_attempts"
    )
    job = conn.execute(
        """
        UPDATE investigation_jobs
        SET status = 'running', attempts = attempts + 1, worker_id = %s, error_message = NULL,
            lease_expires_at = NOW() + make_interval(secs => %s)
        WHERE job_id = (
            SELECT job_id FROM investigation_jobs
            WHERE (status = 'queued' AND run_after <= NOW())
               OR (status = 'running' AND lease_expires_at < NOW() AND attempts < max_attempts)
            ORDER BY job_id
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        RETURNING *
        """,
        (worker_id, LEASE_SECONDS),
    ).fetchone()
    conn.commit()
    return job


def _update_owned(conn: psycopg.Connection, job: Job, assignments: str, params: tuple) -> None:
    """Update a job only while this exact attempt still owns it."""
    cur = conn.execute(
        f"UPDATE investigation_jobs SET {assignments}"
        " WHERE job_id = %s AND worker_id = %s AND attempts = %s AND status = 'running'",
        (*params, job["job_id"], job["worker_id"], job["attempts"]),
    )
    if cur.rowcount != 1:
        conn.rollback()
        raise LeaseLostError(f"Job {job['job_id']} is no longer owned by this worker")


@contextmanager
def _heartbeat(settings: Settings, job: Job) -> Iterator[None]:
    stop = threading.Event()

    def renew() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                with get_conn(settings) as conn:
                    _update_owned(
                        conn,
                        job,
                        "lease_expires_at = NOW() + make_interval(secs => %s)",
                        (LEASE_SECONDS,),
                    )
                    conn.commit()
            except LeaseLostError:
                return
            except psycopg.Error as exc:
                logger.warning("heartbeat_failed", extra={"structured": {"error": str(exc)}})

    thread = threading.Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _investigate(
    conn: psycopg.Connection, alert_id: int, settings: Settings, emb: Any, llm: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    alert = conn.execute(
        "SELECT a.alert_id, a.parent_asin, a.complaint_type, a.period_month, a.p_value, a.alert_severity,"
        " p.title, p.brand"
        " FROM alerts a JOIN products p USING (parent_asin) WHERE a.alert_id = %s",
        (alert_id,),
    ).fetchone()
    bundle = retrieve_evidence(
        conn,
        parent_asin=alert["parent_asin"],
        query=alert["complaint_type"].replace("_", " "),
        embedding_provider=emb,
        complaint_type=alert["complaint_type"],
        since_month=alert["period_month"],
        as_of_month=alert["period_month"],
        prompt_version=PROMPT_VERSION,
        tag_model=settings.llm_model,
        top_k=8,
    )
    conn.commit()  # Do not hold a transaction open during slow AI calls
    bundle = add_photo_evidence(
        conn, bundle, product_title=alert["title"], llm=llm, settings=settings
    )
    state = build_investigation_graph(llm).invoke(
        {
            "product_title": alert["title"],
            "product_brand": alert["brand"],
            "complaint_type": alert["complaint_type"],
            "period_month": alert["period_month"].isoformat(),
            "bundle": bundle,
            "min_reviews": 1 if alert["complaint_type"] == SAFETY_TYPE else 2,
            "safety_alert": alert["complaint_type"] == SAFETY_TYPE,
            "critical_alert": alert["alert_severity"] == "critical",
            "max_retries": 2,
            "retries_used": 0,
            "steps_used": 0,
            "trace": [],
        }
    )
    p_value = alert["p_value"]
    if p_value is not None and p_value >= WEAK_SIGNAL_P and state.get("writer_output"):
        # Added by code, so the AI cannot leave it out
        state["writer_output"].setdefault("caveats", []).append(
            f"The rise itself may be chance: one this large would happen about {p_value:.0%} of"
            " the time even if nothing had changed."
        )
    return alert, state


def _default_providers(settings: Settings, job_id: int) -> tuple[EmbeddingProvider, LLMProvider]:
    return (
        metered_embedding(settings, "investigation_search", job_id=job_id),
        metered_llm(settings, "investigation", job_id=job_id),
    )


def run_job(settings: Settings, job: Job, providers: ProviderFactory = _default_providers) -> str:
    """Run one claimed job and return its new status. Users see only safe error messages."""
    retry = False
    with get_conn(settings) as conn:
        try:
            with _heartbeat(settings, job):
                emb, llm = providers(settings, job["job_id"])
                alert, state = _investigate(conn, job["alert_id"], settings, emb, llm)
            inv_id = save_investigation(
                conn,
                parent_asin=alert["parent_asin"],
                complaint_type=alert["complaint_type"],
                period_month=alert["period_month"],
                state=state,
                alert_id=alert["alert_id"],
                commit=False,
            )
            _update_owned(
                conn,
                job,
                "status = 'completed', investigation_id = %s, finished_at = NOW()",
                (inv_id,),
            )
            conn.commit()
            return "completed"
        except LeaseLostError:
            logger.warning("lease_lost", extra={"structured": {"job_id": job["job_id"]}})
            return "lost"
        except BudgetExceededError as exc:
            error, message = exc, str(exc)
        except RateLimitError as exc:
            error, message, retry = exc, "The AI provider's rate limit was reached.", True
        except ProviderError as exc:
            error, message, retry = exc, "The AI provider returned an error.", True
        except Exception as exc:  # noqa: BLE001 - a bad job must not stop the worker
            error, message = exc, "The investigation failed. See the worker logs."

        logger.error(
            "job_failed",
            extra={"structured": {"job_id": job["job_id"], "error": f"{type(error).__name__}: {error}"[:500]}},
        )
        conn.rollback()
        retry = retry and job["attempts"] < job["max_attempts"]
        try:
            if retry:
                _update_owned(
                    conn,
                    job,
                    "status = 'queued', error_message = %s,"
                    " run_after = NOW() + make_interval(secs => %s)",
                    (message, RETRY_DELAY_SECONDS),
                )
            else:
                _update_owned(
                    conn,
                    job,
                    "status = 'failed', error_message = %s, finished_at = NOW()",
                    (message,),
                )
        except LeaseLostError:
            return "lost"
        conn.commit()
        return "queued" if retry else "failed"
