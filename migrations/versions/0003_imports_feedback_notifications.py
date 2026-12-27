"""Review imports, alert feedback, and Slack notifications."""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

TABLES = """
CREATE TABLE import_batches (
    batch_id     BIGSERIAL PRIMARY KEY,
    source       TEXT NOT NULL,
    filename     TEXT,
    uploaded_by  TEXT NOT NULL,
    rows_total   INTEGER NOT NULL,
    inserted     INTEGER NOT NULL,
    duplicates   INTEGER NOT NULL,
    rejected     INTEGER NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processed_at TIMESTAMPTZ
);
CREATE INDEX idx_import_batches_pending ON import_batches (batch_id) WHERE processed_at IS NULL;

ALTER TABLE reviews
    ADD COLUMN source TEXT NOT NULL DEFAULT 'amazon_2023',
    ADD COLUMN import_batch_id BIGINT REFERENCES import_batches(batch_id),
    -- Stops a review the AI cannot tag from being paid for again and again
    ADD COLUMN tag_attempts SMALLINT NOT NULL DEFAULT 0;
CREATE INDEX idx_reviews_import_batch ON reviews (import_batch_id)
    WHERE import_batch_id IS NOT NULL;

ALTER TABLE products ADD COLUMN recalls_checked_at TIMESTAMPTZ;
UPDATE products SET recalls_checked_at = (SELECT MAX(checked_at) FROM product_recall_links);

ALTER TABLE tickets ADD COLUMN owner_team TEXT, ADD COLUMN due_date DATE;

-- Append only. The latest row for an alert is its current verdict.
CREATE TABLE alert_feedback (
    feedback_id BIGSERIAL PRIMARY KEY,
    alert_id    BIGINT NOT NULL REFERENCES alerts(alert_id) ON DELETE CASCADE,
    verdict     TEXT NOT NULL CHECK (verdict IN ('real', 'false_alarm', 'unsure')),
    comment     TEXT,
    given_by    TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_alert_feedback_alert ON alert_feedback (alert_id, feedback_id DESC);

CREATE TABLE notifications (
    notification_id BIGSERIAL PRIMARY KEY,
    channel         TEXT NOT NULL CHECK (channel IN ('slack')),
    kind            TEXT NOT NULL CHECK (kind IN ('alert', 'alert_critical', 'ticket')),
    ref_id          BIGINT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'sent', 'failed')),
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    error_message   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    sent_at         TIMESTAMPTZ,
    UNIQUE (channel, kind, ref_id)
);
"""

GRANTS = """
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO cva_api, cva_worker, cva_mcp;
GRANT INSERT ON products, reviews, import_batches, alert_feedback TO cva_api;
GRANT SELECT ON import_batches, alert_feedback, notifications TO cva_api;
GRANT SELECT, UPDATE (processed_at) ON import_batches TO cva_worker;
GRANT SELECT, INSERT, UPDATE ON notifications TO cva_worker;
-- The worker refreshes numbers on an alert, never its review status
GRANT UPDATE (alert_severity, complaint_count, total_reviews, complaint_share, baseline_avg_count,
    baseline_avg_share, relative_rise, share_delta) ON alerts TO cva_worker;
"""


def upgrade() -> None:
    driver = op.get_bind().connection.driver_connection
    driver.execute(TABLES)
    driver.execute(GRANTS)


def downgrade() -> None:
    raise NotImplementedError("Restore a backup instead.")
