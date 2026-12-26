-- 監視そのものの停止を、別のワークフローから検知する。表がまだ無い間は何もしない。
SELECT to_regclass('ingestion_ops.quality_metrics') IS NOT NULL AS ready \gset
\if :ready
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM ingestion_ops.quality_metrics WHERE measured_at > now() - interval '48 hours') THEN
    RAISE EXCEPTION 'Data quality has not been measured for 48 hours';
  END IF;
END $$;
\endif
