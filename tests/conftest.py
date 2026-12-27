"""Fixtures for tests that need real PostgreSQL.

Set TEST_DATABASE_URL to a server where databases can be created. Each test file gets its own
cva_test_<random> database, and only that one is dropped.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg.rows import dict_row

from cva.config import Settings

ADMIN_URL = os.getenv("TEST_DATABASE_URL", "")
MODEL = "test-model"


@pytest.fixture(scope="module")
def db_url() -> Iterator[str]:
    if not ADMIN_URL:
        pytest.skip("TEST_DATABASE_URL is not set")
    name = f"cva_test_{uuid.uuid4().hex}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            url = urlsplit(ADMIN_URL)._replace(path=f"/{name}").geturl()
            root = Path(__file__).parents[1]
            with psycopg.connect(url) as conn:  # Upgrade a database that predates migrations
                conn.execute((root / "sql" / "init.sql").read_text(encoding="utf-8"))
            config = Config()
            config.set_main_option("script_location", str(root / "migrations"))
            config.attributes["url"] = url.replace("postgresql://", "postgresql+psycopg://", 1)
            command.upgrade(config, "head")
            command.upgrade(config, "head")  # Running again changes nothing
            yield url
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def conn(db_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(db_url, row_factory=dict_row) as c:
        yield c


@pytest.fixture
def asin(conn: psycopg.Connection) -> str:
    value = uuid.uuid4().hex[:10]
    conn.execute("INSERT INTO products (parent_asin, title) VALUES (%s, 'Tea')", (value,))
    conn.commit()
    return value


@pytest.fixture
def settings(db_url: str) -> Settings:
    u = urlsplit(db_url)
    return Settings(
        _env_file=None,
        postgres_host=u.hostname,
        postgres_port=u.port,
        postgres_user=u.username,
        postgres_password=u.password,
        postgres_db=u.path[1:],
        llm_model=MODEL,
        llm_daily_budget_usd=1000,
    )


@pytest.fixture
def alert(conn, asin) -> Iterator[int]:
    alert_id = conn.execute(
        "INSERT INTO alerts (parent_asin, complaint_type, period_month, rule_version,"
        " alert_severity, complaint_count, total_reviews, complaint_share, baseline_avg_count,"
        " baseline_avg_share, share_delta, thresholds_json) VALUES"
        " (%s, 'expired_stale', '2023-03-01', 't', 'high', 6, 10, 0.6, 1, 0.1, 0.5, '{}')"
        " RETURNING alert_id",
        (asin,),
    ).fetchone()["alert_id"]
    conn.commit()
    yield alert_id
    conn.rollback()
    conn.execute("DELETE FROM investigation_jobs")
    conn.commit()
