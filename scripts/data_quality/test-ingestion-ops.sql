-- For isolated PostgreSQL CI only.
CREATE ROLE anon;
CREATE ROLE authenticated;
CREATE ROLE service_role;
\i scripts/data_quality/ingestion_ops.sql
\i scripts/data_quality/ingestion_ops.sql
INSERT INTO ingestion_ops.date_runs(run_id,source,release_date,status)
VALUES ('11111111-1111-1111-1111-111111111111','FANZA','2026-09-07','started');
UPDATE ingestion_ops.date_runs SET status='success',finished_at=now(),fetched=5,succeeded=5,failed=0
WHERE run_id='11111111-1111-1111-1111-111111111111';
DO $$ BEGIN
 IF (SELECT count(*) FROM ingestion_ops.date_runs WHERE status='success') <> 1 THEN
  RAISE EXCEPTION 'checkpoint failed';
 END IF;
 IF has_schema_privilege('anon','ingestion_ops','USAGE') OR has_schema_privilege('authenticated','ingestion_ops','USAGE') OR
    has_table_privilege('service_role','ingestion_ops.date_runs','SELECT') THEN
  RAISE EXCEPTION 'private operational data exposed';
 END IF;
 BEGIN
  INSERT INTO ingestion_ops.date_runs(run_id,source,release_date,status,finished_at)
  VALUES ('22222222-2222-2222-2222-222222222222','FANZA','2026-09-07','success',now());
  RAISE EXCEPTION 'incomplete success accepted';
 EXCEPTION WHEN check_violation THEN NULL;
 END;
END $$;
