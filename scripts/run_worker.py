"""CLI: Run queued investigations until stopped. Finishes the current job before exiting."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import threading
import uuid

import psycopg

from cva.agents.jobs import claim_job, logger, run_job
from cva.config import get_settings
from cva.db import get_conn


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
    while not stop.is_set():
        try:
            with get_conn(settings) as conn:
                job = claim_job(conn, worker_id)
            if job:
                status = run_job(settings, job)
                logger.info(
                    "job_finished", extra={"structured": {"job_id": job["job_id"], "status": status}}
                )
                continue
        except psycopg.OperationalError as exc:
            logger.error("database_unavailable", extra={"structured": {"error": str(exc)[:300]}})
        if args.once:
            return
        stop.wait(args.poll_seconds)


if __name__ == "__main__":
    main()
