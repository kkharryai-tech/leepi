-- ============================================================
-- Performance Indexes for Admin Dashboard Metrics
-- ============================================================
-- Run this via Railway CLI or Railway dashboard SQL console
--
-- Railway CLI:
--   railway run psql < add_performance_indexes.sql
--
-- Or execute each statement individually in Railway SQL console
-- ============================================================

-- Usage Events Indexes (for token, cost, and API metrics)
-- ============================================================

-- Single column index on created_at (for time-based queries)
CREATE INDEX IF NOT EXISTS ix_usage_events_created_at
ON usage_events(created_at);

-- Single column index on event_type (for grouping by feature)
CREATE INDEX IF NOT EXISTS ix_usage_events_event_type
ON usage_events(event_type);

-- Composite index for queries filtering by both created_at and event_type
-- This is critical for queries like: "tokens by feature in the last 7 days"
CREATE INDEX IF NOT EXISTS ix_usage_events_created_at_event_type
ON usage_events(created_at, event_type);

-- Composite index for organization-scoped queries
-- Useful for per-org analytics in the future
CREATE INDEX IF NOT EXISTS ix_usage_events_org_created_at
ON usage_events(organization_id, created_at);

-- Log Records Indexes (for error tracking and reliability metrics)
-- ============================================================

-- Single column index on logged_at (for time-based error queries)
CREATE INDEX IF NOT EXISTS ix_log_records_logged_at
ON log_records(logged_at);

-- Single column index on level (for filtering by error/warning/info)
CREATE INDEX IF NOT EXISTS ix_log_records_level
ON log_records(level);

-- Composite index for queries filtering by both logged_at and level
-- This is critical for queries like: "errors in the last 24 hours"
CREATE INDEX IF NOT EXISTS ix_log_records_logged_at_level
ON log_records(logged_at, level);

-- Composite index for source and level filtering
-- Useful for queries like: "backend errors" or "database warnings"
CREATE INDEX IF NOT EXISTS ix_log_records_source_level
ON log_records(source, level);

-- ============================================================
-- Verification Queries
-- ============================================================
-- Run these after creating indexes to verify they exist:
--
-- SELECT indexname, tablename
-- FROM pg_indexes
-- WHERE tablename IN ('usage_events', 'log_records')
-- AND indexname LIKE 'ix_%'
-- ORDER BY tablename, indexname;
--
-- Expected output: 8 indexes total (4 for each table)
-- ============================================================
