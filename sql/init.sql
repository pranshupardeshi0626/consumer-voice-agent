-- Consumer Voice Agent schema (PostgreSQL 16 + pgvector)
-- FROZEN: this is migration 0001. Make every later change as a new file in migrations/versions.
-- Note: Raw user_id from Amazon Reviews 2023 is NEVER stored.
-- Only a salted SHA-256 fingerprint (dedup_key) is used for idempotent deduplication.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS products (
    parent_asin      TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    brand            TEXT,
    store            TEXT,
    main_category    TEXT,
    categories       JSONB NOT NULL DEFAULT '[]'::jsonb,
    upc              TEXT,
    price            NUMERIC(10, 2),
    average_rating   REAL,
    rating_number    INTEGER,
    features         JSONB NOT NULL DEFAULT '[]'::jsonb,
    description      JSONB NOT NULL DEFAULT '[]'::jsonb,
    active_months    INTEGER NOT NULL DEFAULT 0,
    selected_reviews INTEGER NOT NULL DEFAULT 0,
    first_review_at  TIMESTAMPTZ,
    last_review_at   TIMESTAMPTZ,
    ingested_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_products_brand ON products (brand);
CREATE INDEX IF NOT EXISTS idx_products_upc ON products (upc);

CREATE TABLE IF NOT EXISTS reviews (
    review_id         BIGSERIAL PRIMARY KEY,
    dedup_key         TEXT NOT NULL UNIQUE,
    parent_asin       TEXT NOT NULL REFERENCES products(parent_asin) ON DELETE CASCADE,
    asin              TEXT NOT NULL,
    rating            REAL NOT NULL CHECK (rating >= 1.0 AND rating <= 5.0),
    title             TEXT NOT NULL,
    text              TEXT NOT NULL,
    review_ts_ms      BIGINT NOT NULL,
    review_at         TIMESTAMPTZ NOT NULL,
    review_month      DATE NOT NULL,  -- first day of UTC month, e.g. 2022-03-01
    helpful_vote      INTEGER NOT NULL DEFAULT 0,
    verified_purchase BOOLEAN NOT NULL DEFAULT FALSE,
    has_images        BOOLEAN NOT NULL DEFAULT FALSE,
    image_count       INTEGER NOT NULL DEFAULT 0,
    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_reviews_product_month ON reviews (parent_asin, review_month);
CREATE INDEX IF NOT EXISTS idx_reviews_rating ON reviews (rating);
CREATE INDEX IF NOT EXISTS idx_reviews_review_at ON reviews (review_at);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id            BIGSERIAL PRIMARY KEY,
    started_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at       TIMESTAMPTZ,
    status            TEXT NOT NULL,  -- running | completed | failed
    reviews_scanned   BIGINT NOT NULL DEFAULT 0,
    reviews_skipped   BIGINT NOT NULL DEFAULT 0,
    duplicates_dropped BIGINT NOT NULL DEFAULT 0,
    products_selected INTEGER NOT NULL DEFAULT 0,
    reviews_loaded    INTEGER NOT NULL DEFAULT 0,
    notes             TEXT
);

-- === Phase 2: Tagging & LLM Cache ===

CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key       TEXT PRIMARY KEY,
    provider        TEXT NOT NULL,
    model           TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    response_json   TEXT NOT NULL,
    input_tokens    INTEGER NOT NULL DEFAULT 0,
    output_tokens   INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS review_tags (
    tag_id            BIGSERIAL PRIMARY KEY,
    review_id         BIGINT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
    prompt_version    TEXT NOT NULL,
    provider          TEXT NOT NULL,
    model             TEXT NOT NULL,
    complaint_type    TEXT NOT NULL CHECK (complaint_type IN (
        'safety_illness',
        'expired_stale',
        'packaging_damage',
        'quality_taste',
        'wrong_missing_item',
        'other_complaint',
        'no_complaint'
    )),
    severity          TEXT NOT NULL CHECK (severity IN (
        'none', 'low', 'medium', 'high', 'critical'
    )),
    exact_quote       TEXT,              -- NULL if no_complaint OR quote failed substring check
    raw_quote         TEXT,              -- Original quote returned by LLM (for audit/eval)
    quote_verified    BOOLEAN NOT NULL DEFAULT FALSE,
    rejection_reason  TEXT,              -- Why quote/output was rejected, if any
    confidence        REAL CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    tagged_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (review_id, prompt_version, model)
);

CREATE INDEX IF NOT EXISTS idx_review_tags_type ON review_tags (complaint_type);
CREATE INDEX IF NOT EXISTS idx_review_tags_review ON review_tags (review_id);
CREATE INDEX IF NOT EXISTS idx_review_tags_verified ON review_tags (quote_verified);

-- === Phase 4: Deterministic Monthly Metrics & Alerts ===

CREATE TABLE IF NOT EXISTS monthly_metrics (
    metric_id            BIGSERIAL PRIMARY KEY,
    parent_asin          TEXT NOT NULL REFERENCES products(parent_asin) ON DELETE CASCADE,
    period_month         DATE NOT NULL,
    complaint_type       TEXT NOT NULL,
    prompt_version       TEXT NOT NULL,
    model                TEXT NOT NULL,
    total_reviews        INTEGER NOT NULL,
    tagged_reviews       INTEGER NOT NULL,
    complaint_count      INTEGER NOT NULL,
    complaint_share      REAL NOT NULL,
    baseline_months      INTEGER NOT NULL,
    baseline_avg_count   REAL NOT NULL,
    baseline_avg_share   REAL NOT NULL,
    relative_rise        REAL,
    share_delta          REAL NOT NULL,
    computed_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (parent_asin, period_month, complaint_type, prompt_version, model)
);

ALTER TABLE monthly_metrics ADD COLUMN IF NOT EXISTS baseline_complete BOOLEAN;

CREATE INDEX IF NOT EXISTS idx_monthly_metrics_prod_month
    ON monthly_metrics (parent_asin, period_month);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id             BIGSERIAL PRIMARY KEY,
    parent_asin          TEXT NOT NULL REFERENCES products(parent_asin) ON DELETE CASCADE,
    complaint_type       TEXT NOT NULL,
    period_month         DATE NOT NULL,
    rule_version         TEXT NOT NULL,
    alert_severity       TEXT NOT NULL CHECK (alert_severity IN ('warning', 'high', 'critical')),
    complaint_count      INTEGER NOT NULL,
    total_reviews        INTEGER NOT NULL,
    complaint_share      REAL NOT NULL,
    baseline_avg_count   REAL NOT NULL,
    baseline_avg_share   REAL NOT NULL,
    relative_rise        REAL,
    share_delta          REAL NOT NULL,
    thresholds_json      JSONB NOT NULL,
    status               TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'investigating', 'approved', 'rejected', 'needs_evidence', 'ticket_created')),
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (parent_asin, complaint_type, period_month, rule_version)
);

CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts (status);
CREATE INDEX IF NOT EXISTS idx_alerts_month ON alerts (period_month);

-- === Phase 5: pgvector Embeddings & openFDA Recall Records ===

CREATE TABLE IF NOT EXISTS review_embeddings (
    review_id   BIGINT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
    provider    TEXT NOT NULL,
    model       TEXT NOT NULL,
    dimensions  INTEGER NOT NULL,
    embedding   vector(768) NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (review_id, model)
);

CREATE INDEX IF NOT EXISTS idx_review_embeddings_hnsw
    ON review_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS fda_recalls (
    recall_number          TEXT PRIMARY KEY,
    event_id               TEXT,
    status                 TEXT,
    classification         TEXT,
    recalling_firm         TEXT,
    product_description    TEXT,
    reason_for_recall      TEXT,
    code_info              TEXT,
    distribution_pattern   TEXT,
    voluntary_mandated     TEXT,
    recall_initiation_date DATE,
    report_date            DATE,
    raw_json               JSONB NOT NULL,
    fetched_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_fda_recalls_date ON fda_recalls (recall_initiation_date);

CREATE TABLE IF NOT EXISTS product_recall_links (
    parent_asin        TEXT NOT NULL REFERENCES products(parent_asin) ON DELETE CASCADE,
    recall_number      TEXT NOT NULL REFERENCES fda_recalls(recall_number) ON DELETE CASCADE,
    match_level        TEXT NOT NULL CHECK (match_level IN ('exact_upc', 'strong_brand_product', 'contextual_only')),
    applies_to_product BOOLEAN NOT NULL,
    match_reason       TEXT NOT NULL,
    checked_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (parent_asin, recall_number)
);

-- === Phase 6: Multi-Agent Investigation Trace ===

CREATE TABLE IF NOT EXISTS investigations (
    investigation_id    BIGSERIAL PRIMARY KEY,
    alert_id            BIGINT REFERENCES alerts(alert_id) ON DELETE SET NULL,
    parent_asin         TEXT NOT NULL REFERENCES products(parent_asin) ON DELETE CASCADE,
    complaint_type      TEXT NOT NULL,
    period_month        DATE,
    status              TEXT NOT NULL CHECK (status IN ('supported', 'insufficient_evidence', 'failed')),
    retries_used        INTEGER NOT NULL DEFAULT 0,
    steps_used          INTEGER NOT NULL DEFAULT 0,
    findings_json       JSONB NOT NULL,
    checker_json        JSONB NOT NULL,
    recommendation_json JSONB NOT NULL,
    trace_json          JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_investigations_product ON investigations (parent_asin);
CREATE INDEX IF NOT EXISTS idx_investigations_status ON investigations (status);

-- === Phase 7: Human Approvals & Gated Tickets ===
-- Design invariant: Agents & MCP tools can NEVER insert into `approvals`.
-- `tickets.approval_id` is NOT NULL UNIQUE and references `approvals(approval_id)`,
-- giving database-level enforcement on top of the code-level gate in `create_ticket`.

CREATE TABLE IF NOT EXISTS approvals (
    approval_id      BIGSERIAL PRIMARY KEY,
    investigation_id BIGINT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    alert_id         BIGINT REFERENCES alerts(alert_id) ON DELETE SET NULL,
    decision         TEXT NOT NULL CHECK (decision IN ('approved', 'rejected', 'needs_evidence')),
    decided_by       TEXT NOT NULL CHECK (length(trim(decided_by)) > 0),
    decision_source  TEXT NOT NULL DEFAULT 'human_ui' CHECK (decision_source = 'human_ui'),
    comment          TEXT,
    decided_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_approvals_investigation ON approvals (investigation_id);
CREATE INDEX IF NOT EXISTS idx_approvals_decision ON approvals (decision);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id        BIGSERIAL PRIMARY KEY,
    approval_id      BIGINT NOT NULL UNIQUE REFERENCES approvals(approval_id) ON DELETE RESTRICT,
    investigation_id BIGINT NOT NULL REFERENCES investigations(investigation_id) ON DELETE RESTRICT,
    parent_asin      TEXT NOT NULL REFERENCES products(parent_asin) ON DELETE RESTRICT,
    title            TEXT NOT NULL,
    body             TEXT NOT NULL,
    priority         TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'critical')),
    status           TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'in_progress', 'closed')),
    cited_sources    JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tickets_product ON tickets (parent_asin);

-- One ticket per investigation, however many times it is approved.
CREATE UNIQUE INDEX IF NOT EXISTS uq_tickets_investigation ON tickets (investigation_id);

-- A foreign key only proves an approval row exists. This trigger proves it says "approved",
-- belongs to the same investigation, and is still the latest decision.
CREATE OR REPLACE FUNCTION enforce_ticket_approval() RETURNS trigger AS $$
DECLARE
    latest RECORD;
BEGIN
    -- Serializes with decisions, which lock the same investigation row.
    PERFORM 1 FROM investigations WHERE investigation_id = NEW.investigation_id FOR UPDATE;
    SELECT approval_id, decision INTO latest
    FROM approvals
    WHERE investigation_id = NEW.investigation_id
    ORDER BY approval_id DESC
    LIMIT 1;
    IF latest.approval_id IS DISTINCT FROM NEW.approval_id
       OR latest.decision IS DISTINCT FROM 'approved' THEN
        RAISE EXCEPTION 'ticket blocked: approval % is not the latest approved decision for investigation %',
            NEW.approval_id, NEW.investigation_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER trg_ticket_approval
    BEFORE INSERT OR UPDATE OF approval_id, investigation_id ON tickets
    FOR EACH ROW EXECUTE FUNCTION enforce_ticket_approval();
CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets (status);

-- === Phase 8: Auth Users (RBAC), Weekly Briefs, Job Runs, Telemetry ===

CREATE TABLE IF NOT EXISTS users (
    user_id        BIGSERIAL PRIMARY KEY,
    email          TEXT NOT NULL UNIQUE,
    display_name   TEXT NOT NULL,
    password_hash  TEXT NOT NULL,
    role           TEXT NOT NULL CHECK (role IN ('viewer', 'approver')),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS weekly_briefs (
    brief_id        BIGSERIAL PRIMARY KEY,
    week_start      DATE NOT NULL,
    week_end        DATE NOT NULL,
    period_month    DATE NOT NULL,
    brief_version   TEXT NOT NULL DEFAULT 'b1.0',
    headline        TEXT NOT NULL,
    summary_md      TEXT NOT NULL,
    stats_json      JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (week_start, week_end, brief_version)
);

CREATE TABLE IF NOT EXISTS job_runs (
    job_run_id      BIGSERIAL PRIMARY KEY,
    job_name        TEXT NOT NULL,
    idempotency_key TEXT,
    status          TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    attempts        INTEGER NOT NULL DEFAULT 1,
    duration_ms     INTEGER,
    details_json    JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message   TEXT,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_job_runs_name_status ON job_runs (job_name, status);

CREATE TABLE IF NOT EXISTS llm_usage_logs (
    usage_id       BIGSERIAL PRIMARY KEY,
    task_name      TEXT NOT NULL,
    provider       TEXT NOT NULL,
    model          TEXT NOT NULL,
    input_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    latency_ms     INTEGER,
    est_cost_usd   NUMERIC(10, 6) NOT NULL DEFAULT 0,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
