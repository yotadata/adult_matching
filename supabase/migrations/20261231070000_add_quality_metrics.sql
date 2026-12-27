-- データ品質指標の履歴と異常の状態。件数と割合だけを持ち、作品や利用者の情報は入れない。
CREATE TABLE IF NOT EXISTS ingestion_ops.quality_metrics (
  measured_on date NOT NULL,            -- JST の計測日。同じ日の再実行は同じ行を更新する
  metric_id text NOT NULL,
  source text NOT NULL,
  definition_version integer NOT NULL,
  status text NOT NULL CHECK (status IN ('ok', 'no_target', 'not_measured', 'failed')),
  numerator numeric,
  denominator numeric,
  value numeric,
  measured_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (measured_on, metric_id, source, definition_version),
  CHECK ((status = 'ok') = (value IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS ingestion_ops.quality_alerts (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  metric_id text NOT NULL,
  source text NOT NULL,
  opened_at timestamptz NOT NULL DEFAULT now(),
  opened_value numeric,
  open_notified_at timestamptz,
  resolved_at timestamptz,
  resolve_notified_at timestamptz
);
-- 解消していない異常は指標と情報源ごとに 1 件だけ
CREATE UNIQUE INDEX IF NOT EXISTS quality_alerts_open_idx
  ON ingestion_ops.quality_alerts (metric_id, source) WHERE resolved_at IS NULL;
ALTER TABLE ingestion_ops.quality_metrics ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_ops.quality_alerts ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON ingestion_ops.quality_metrics, ingestion_ops.quality_alerts FROM PUBLIC, anon, authenticated, service_role;
