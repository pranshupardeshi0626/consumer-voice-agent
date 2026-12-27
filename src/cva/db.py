"""PostgreSQL connection helpers using psycopg 3."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from cva.config import Settings


@contextmanager
def get_conn(settings: Settings) -> Iterator[psycopg.Connection]:
    """Yield a new psycopg connection using dict rows by default."""
    conn = psycopg.connect(settings.database_url, row_factory=dict_row)
    try:
        yield conn
    finally:
        conn.close()


@lru_cache(maxsize=4)
def _get_pool(database_url: str) -> ConnectionPool:
    return ConnectionPool(
        database_url,
        min_size=0,
        max_size=5,
        timeout=10,
        kwargs={"row_factory": dict_row},
        check=ConnectionPool.check_connection,
        open=True,
    )


@contextmanager
def get_pooled_conn(settings: Settings) -> Iterator[psycopg.Connection]:
    """Yield a pooled connection for long-running servers. Commits on success."""
    with _get_pool(settings.database_url).connection() as conn:
        yield conn
