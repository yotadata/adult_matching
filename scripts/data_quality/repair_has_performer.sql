-- Idempotent repair: existing relations are authoritative; no IDs/relations are changed.
BEGIN;
SET LOCAL statement_timeout = '120s';
SET LOCAL lock_timeout = '5s';
WITH repaired AS (
  UPDATE public.videos v
  SET has_performer = EXISTS (
    SELECT 1 FROM public.video_performers vp WHERE vp.video_id = v.id
  )
  WHERE has_performer IS DISTINCT FROM EXISTS (
    SELECT 1 FROM public.video_performers vp WHERE vp.video_id = v.id
  )
  RETURNING source
)
SELECT source, count(*) AS corrected FROM repaired GROUP BY source ORDER BY source;
COMMIT;
