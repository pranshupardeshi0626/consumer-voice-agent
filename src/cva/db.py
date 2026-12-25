"""PostgreSQL connection helpers using psycopg 3."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from cva.config import Settings


@contextmanager
def get_conn(settings: Settings) -> Iterator[psycopg.Connection]:
    """Yield a psycopg connection using dict rows by default."""
    conn = psycopg.connect(settings.database_url, row_factory=dict_row)
    try:
        yield conn
    finally:
        conn.close()


def apply_schema(conn: psycopg.Connection, sql_path: Path = Path("sql/init.sql")) -> None:
    """Apply DDL schema file idempotently."""
    ddl = sql_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(ddl)
    conn.commit()
