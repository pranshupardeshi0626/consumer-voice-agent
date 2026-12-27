"""CLI: Run investigations, process imports, and send notifications until stopped."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import threading
import time
import uuid

import psycopg

from cva.agents.jobs import claim_job, logger, run_job
from cva.automation.notify import send_notifications
from cva.config import get_settings
from cva.db import get_conn
from cva.ingestion.process import process_imports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run queued alert investigations.")
    parser.add_argument("--once", action="store_true", help="Exit when the queue is empty")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()

    settings = get_settings().as_role("worker")
    worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    logger.info("worker_started", extra={"structured": {"worker_id": worker_id}})
    imports_paused_until = 0.0
    import_failures = 0
    while not stop.is_set():
        busy = False
        try:
            with get_conn(settings) as conn:
                job = claim_job(conn, worker_id)
            if job:
                status = run_job(settings, job)
                logger.info(
                    "job_finished", extra={"structured": {"job_id": job["job_id"], "status": status}}
                )
                busy = True
            elif time.monotonic() >= imports_paused_until:
                try:
                    busy = process_imports(settings)
                    import_failures = 0
                except psycopg.OperationalError:
                    raise
                except Exception as exc:  # noqa: BLE001 - imports must not stop investigations
                    # Rate limit, budget, or a bug: wait 1, 2, 4... up to 60 minutes
                    pause = min(3600, 60 * 2 ** min(import_failures, 6))
                    import_failures += 1
                    imports_paused_until = time.monotonic() + pause
                    logger.error(
                        "imports_paused",
                        extra={
                            "structured": {
                                "seconds": pause,
                                "error": f"{type(exc).__name__}: {exc}"[:300],
                            }
                        },
                    )
            send_notifications(settings)
        except psycopg.OperationalError as exc:
            logger.error("database_unavailable", extra={"structured": {"error": str(exc)[:300]}})
        if busy:
            continue
        if args.once:
            return
        stop.wait(args.poll_seconds)


if __name__ == "__main__":
    main()
