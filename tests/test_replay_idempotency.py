"""Tests for Phase 9 historical replay windows, retry/failure logging, and idempotency."""

from __future__ import annotations

from datetime import date
from typing import Any, Self

import pytest

from cva.automation.replay import (
    iter_months,
    iter_weeks_in_month,
    run_with_retry_and_logging,
)


class _FakeJobCursor:
    def __init__(self, log_updates: list[tuple[str, tuple[Any, ...]]]) -> None:
        self.log_updates = log_updates

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self.log_updates.append((" ".join(sql.lower().split()), params))

    def fetchone(self) -> dict[str, Any]:
        return {"job_run_id": 7}


class _FakeJobConn:
    def __init__(self) -> None:
        self.log_updates: list[tuple[str, tuple[Any, ...]]] = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self) -> _FakeJobCursor:
        return _FakeJobCursor(self.log_updates)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


def test_iter_months_spans_year_boundary() -> None:
    months = iter_months(date(2022, 11, 15), date(2023, 2, 1))
    assert months == [
        date(2022, 11, 1),
        date(2022, 12, 1),
        date(2023, 1, 1),
        date(2023, 2, 1),
    ]


def test_iter_weeks_in_month_covers_every_day_without_overlap() -> None:
    windows = iter_weeks_in_month(date(2023, 2, 1))
    assert windows[0][0] == date(2023, 2, 1)
    assert windows[-1][1] == date(2023, 2, 28)
    assert len(windows) == 4

    windows_sep = iter_weeks_in_month(date(2023, 9, 1))
    assert windows_sep[-1][1] == date(2023, 9, 30)
    assert len(windows_sep) == 5  # days 1-7, 8-14, 15-21, 22-28, 29-30


def test_run_with_retry_succeeds_after_transient_failure() -> None:
    conn = _FakeJobConn()
    calls = {"n": 0}

    def flaky() -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("temporary db blip")
        return {"ok": True}

    run_id, details = run_with_retry_and_logging(
        conn,
        job_name="flaky_job",
        idempotency_key="k1",
        fn=flaky,
        max_attempts=3,
        base_delay_seconds=0.0,
    )
    assert run_id == 7
    assert details == {"ok": True}
    assert calls["n"] == 2
    assert conn.rollbacks == 1
    assert any("status = 'completed'" in sql for sql, _ in conn.log_updates)
    completed_params = next(p for sql, p in conn.log_updates if "status = 'completed'" in sql)
    assert completed_params[0] == 2  # recorded 2 attempts


def test_run_with_retry_logs_failure_when_attempts_exhausted() -> None:
    conn = _FakeJobConn()

    def always_fail() -> dict[str, Any]:
        raise ValueError("permanent bad input")

    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        run_with_retry_and_logging(
            conn,
            job_name="broken_job",
            idempotency_key="k2",
            fn=always_fail,
            max_attempts=2,
            base_delay_seconds=0.0,
        )
    assert any("status = 'failed'" in sql for sql, _ in conn.log_updates)
    failed_params = next(p for sql, p in conn.log_updates if "status = 'failed'" in sql)
    assert failed_params[0] == 2
    assert "ValueError: permanent bad input" in failed_params[2]
