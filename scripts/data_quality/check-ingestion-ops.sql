BEGIN READ ONLY;
SET LOCAL statement_timeout='30s';
WITH days AS (
 SELECT generate_series('2026-09-07'::date,((now() AT TIME ZONE 'Asia/Tokyo')::date-1),interval '1 day')::date AS day
), sources AS (SELECT unnest(ARRAY['FANZA','FANZA_AMATEUR']) AS source),
done AS (SELECT DISTINCT source,release_date FROM ingestion_ops.date_runs WHERE status='success')
SELECT s.source,
       count(*) FILTER (WHERE done.release_date IS NULL) AS pending_days,
       max(done.release_date) AS latest_completed_date,
       (SELECT max(finished_at) FROM ingestion_ops.date_runs r WHERE r.source=s.source AND r.status='success') AS last_success,
       (SELECT count(*) FROM ingestion_ops.date_runs r WHERE r.source=s.source AND r.status='started' AND r.started_at<now()-interval '4 hours') AS interrupted_attempts
FROM sources s CROSS JOIN days d LEFT JOIN done ON done.source=s.source AND done.release_date=d.day
GROUP BY s.source ORDER BY s.source;
DO $$ BEGIN
 IF EXISTS (
   SELECT 1 FROM (VALUES ('FANZA'),('FANZA_AMATEUR')) s(source)
   WHERE NOT EXISTS (
     SELECT 1 FROM ingestion_ops.date_runs r
     WHERE r.source=s.source AND r.status='success'
       AND r.release_date >= ((now() AT TIME ZONE 'Asia/Tokyo')::date-2)
       AND r.finished_at >= now()-interval '48 hours'
   )
 ) THEN RAISE EXCEPTION 'Recent FANZA ingestion is missing or stale'; END IF;
END $$;
COMMIT;
