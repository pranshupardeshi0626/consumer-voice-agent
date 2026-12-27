"""Baseline: the schema that existed before Alembic. Safe to run on an existing database."""

from pathlib import Path

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    sql = (Path(__file__).parents[2] / "sql" / "init.sql").read_text(encoding="utf-8")
    # The driver connection runs the script as is, without treating : or % as parameters
    op.get_bind().connection.driver_connection.execute(sql)


def downgrade() -> None:
    raise NotImplementedError("Restore a backup instead.")
