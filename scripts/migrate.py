"""CLI: Upgrade the database schema and set passwords for the limited database roles."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from psycopg import sql

from cva.config import get_settings
from cva.db import get_conn


def main() -> None:
    settings = get_settings()
    roles = ("api", "worker", "mcp")
    for role in roles:
        settings.as_role(role)  # Fail before changing anything if a password is missing

    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parents[1] / "migrations"))
    command.upgrade(config, "head")

    with get_conn(settings) as conn:
        for role in roles:
            limited = settings.as_role(role)
            conn.execute(
                sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(limited.postgres_user), sql.Literal(limited.postgres_password)
                )
            )
        conn.commit()
    print("Database is up to date and limited roles are ready.")


if __name__ == "__main__":
    main()
