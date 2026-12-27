-- Operational counts only. No source payload, personal data or user activity.
CREATE SCHEMA IF NOT EXISTS ingestion_ops;
REVOKE ALL ON SCHEMA ingestion_ops FROM PUBLIC, anon, authenticated, service_role;
CREATE TABLE IF NOT EXISTS ingestion_ops.date_runs (
  run_id uuid PRIMARY KEY,
  source text NOT NULL CHECK (source IN ('FANZA', 'FANZA_AMATEUR', 'mgs')),
  release_date date NOT NULL,
  status text NOT NULL CHECK (status IN ('started','success','failed')),
  started_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz,
  workflow_run_id text,
  fetched integer CHECK (fetched >= 0),
  succeeded integer CHECK (succeeded >= 0),
  failed integer CHECK (failed >= 0),
  CHECK ((status = 'started') = (finished_at IS NULL)),
  CHECK (status <> 'success' OR (fetched IS NOT NULL AND succeeded IS NOT NULL AND failed IS NOT NULL AND succeeded = fetched AND failed = 0))
);
ALTER TABLE ingestion_ops.date_runs ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON ingestion_ops.date_runs FROM PUBLIC, anon, authenticated, service_role;
CREATE INDEX IF NOT EXISTS date_runs_source_day_success_idx
 ON ingestion_ops.date_runs (source,release_date) WHERE status='success';
