-- 取得元の総件数と、実行の種類(取り込み・再照合)を日付ごとの記録に残す。
ALTER TABLE ingestion_ops.date_runs
  ADD COLUMN IF NOT EXISTS source_total integer CHECK (source_total >= 0),
  ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'ingest' CHECK (kind IN ('ingest', 'reconcile'));
