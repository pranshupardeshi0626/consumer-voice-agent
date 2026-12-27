"""Investigation job queue, limited database roles, login throttling, and usage tracking."""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TABLES = """
ALTER TABLE users ADD COLUMN is_active BOOLEAN NOT NULL DEFAULT TRUE;
-- Raising this signs the user out everywhere
ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0;

CREATE TABLE login_failures (
    failure_id BIGSERIAL PRIMARY KEY,
    email      TEXT NOT NULL,
    ip         TEXT NOT NULL,
    failed_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_login_failures_email ON login_failures (email, failed_at);
CREATE INDEX idx_login_failures_ip ON login_failures (ip, failed_at);

CREATE TABLE investigation_jobs (
    job_id           BIGSERIAL PRIMARY KEY,
    alert_id         BIGINT NOT NULL REFERENCES alerts(alert_id) ON DELETE CASCADE,
    requested_by     TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    attempts         INTEGER NOT NULL DEFAULT 0,
    max_attempts     INTEGER NOT NULL DEFAULT 2,
    run_after        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    worker_id        TEXT,
    lease_expires_at TIMESTAMPTZ,
    investigation_id BIGINT REFERENCES investigations(investigation_id) ON DELETE SET NULL,
    error_message    TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at      TIMESTAMPTZ
);
-- One active job per alert, so repeated clicks never pay twice
CREATE UNIQUE INDEX uq_investigation_jobs_active
    ON investigation_jobs (alert_id) WHERE status IN ('queued', 'running');

ALTER TABLE llm_usage_logs
    ADD COLUMN job_id BIGINT REFERENCES investigation_jobs(job_id) ON DELETE SET NULL;
CREATE INDEX idx_llm_usage_logs_created ON llm_usage_logs (created_at);
"""

FUNCTIONS = """
-- Lets limited roles serialize on an investigation without permission to change it
CREATE FUNCTION lock_investigation(p_id BIGINT) RETURNS VOID AS $$
BEGIN
    PERFORM 1 FROM public.investigations WHERE investigation_id = p_id FOR UPDATE;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp;

ALTER FUNCTION enforce_ticket_approval() SECURITY DEFINER;
ALTER FUNCTION enforce_ticket_approval() SET search_path = public, pg_temp;
REVOKE ALL ON FUNCTION lock_investigation(BIGINT), enforce_ticket_approval() FROM PUBLIC;
"""

# Roles are created without a login. scripts/migrate.py sets passwords from the environment.
ROLES = """
DO $$
DECLARE r TEXT;
BEGIN
    FOREACH r IN ARRAY ARRAY['cva_api', 'cva_worker', 'cva_mcp'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
            EXECUTE format('CREATE ROLE %I NOLOGIN', r);
        END IF;
    END LOOP;
END;
$$;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO cva_api, cva_worker, cva_mcp;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO cva_api, cva_worker, cva_mcp;
GRANT EXECUTE ON FUNCTION lock_investigation(BIGINT) TO cva_api, cva_mcp;

GRANT SELECT ON products, reviews, review_tags, review_embeddings, monthly_metrics, alerts,
    fda_recalls, product_recall_links, investigations, approvals, tickets, llm_usage_logs
    TO cva_api, cva_worker, cva_mcp;

-- API: records human decisions and tickets. Cannot edit either afterwards.
GRANT SELECT ON users, ingestion_runs, llm_cache, weekly_briefs, job_runs TO cva_api;
GRANT SELECT, INSERT ON investigation_jobs TO cva_api;
GRANT SELECT, INSERT, DELETE ON login_failures TO cva_api;
GRANT INSERT ON approvals, tickets TO cva_api;
GRANT UPDATE (status) ON alerts TO cva_api;

-- Worker: runs pipelines and AI. Cannot approve, create tickets, or read accounts.
GRANT SELECT, INSERT, UPDATE ON ingestion_runs, weekly_briefs, job_runs TO cva_worker;
GRANT INSERT, UPDATE ON products, reviews, monthly_metrics, fda_recalls, product_recall_links
    TO cva_worker;
GRANT SELECT, INSERT ON llm_cache TO cva_worker;
GRANT INSERT ON review_tags, review_embeddings, alerts, investigations, llm_usage_logs
    TO cva_worker;
GRANT SELECT, UPDATE ON investigation_jobs TO cva_worker;

-- MCP: AI agents connect here. Can file an approved ticket but can never record an approval.
GRANT INSERT ON tickets, llm_usage_logs TO cva_mcp;
GRANT UPDATE (status) ON alerts TO cva_mcp;
"""


def upgrade() -> None:
    driver = op.get_bind().connection.driver_connection
    for sql in (TABLES, FUNCTIONS, ROLES):
        driver.execute(sql)


def downgrade() -> None:
    raise NotImplementedError("Restore a backup instead.")
