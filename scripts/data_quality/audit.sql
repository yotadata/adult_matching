-- Single read-only snapshot; no record-level data leaves the database.
BEGIN READ ONLY;
SET LOCAL statement_timeout = '90s';
WITH per_source AS (
  SELECT source, count(*) AS total,
    count(*) FILTER (WHERE has_performer IS DISTINCT FROM EXISTS (
      SELECT 1 FROM public.video_performers vp WHERE vp.video_id=v.id
    )) AS mismatches,
    max(created_at) AS last_created,
    count(*) FILTER (WHERE created_at >= now() - interval '30 days') AS created_30d
  FROM public.videos v GROUP BY source
), ranking AS (
  SELECT source, count(*) AS total, max(updated_at) AS last_updated
  FROM public.fanza_rankings GROUP BY source
)
SELECT json_build_object(
  'observed_at', now(),
  'sources', coalesce((SELECT json_agg(per_source ORDER BY source) FROM per_source),'[]'::json),
  'ranking', coalesce((SELECT json_agg(ranking ORDER BY source) FROM ranking),'[]'::json)
);
COMMIT;
