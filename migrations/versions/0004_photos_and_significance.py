"""Customer photo checks and a statistical test for spike alerts."""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

SQL = """
CREATE TABLE review_photos (
    photo_id        BIGSERIAL PRIMARY KEY,
    review_id       BIGINT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
    url             TEXT NOT NULL CHECK (url LIKE 'https://%'),
    status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'checked', 'failed')),
    problem_visible BOOLEAN,
    complaint_type  TEXT,
    description     TEXT,
    model           TEXT,
    error_message   TEXT,
    checked_at      TIMESTAMPTZ,
    UNIQUE (review_id, url)
);

-- Chance of a rise this large if nothing had changed. NULL for safety reports, which skip the test.
ALTER TABLE alerts ADD COLUMN p_value DOUBLE PRECISION;

GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO cva_api, cva_worker;
GRANT SELECT, INSERT ON review_photos TO cva_api;
GRANT SELECT, INSERT, UPDATE ON review_photos TO cva_worker;
GRANT UPDATE (p_value) ON alerts TO cva_worker;
"""


def upgrade() -> None:
    op.get_bind().connection.driver_connection.execute(SQL)


def downgrade() -> None:
    raise NotImplementedError("Restore a backup instead.")
