"""Alembic environment. Connects as the admin user unless a caller supplies a URL."""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine, text

from cva.config import get_settings

url = context.config.attributes.get("url") or get_settings().sqlalchemy_url

with create_engine(url).connect() as connection:
    context.configure(connection=connection)
    with context.begin_transaction():
        # Two deployments starting together must not migrate at the same time
        connection.execute(text("SELECT pg_advisory_xact_lock(hashtext('cva_migrations'))"))
        context.run_migrations()
