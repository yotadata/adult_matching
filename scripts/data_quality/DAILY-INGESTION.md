# FANZA catalog ingestion
- Independent from ML; uses the existing FANZA API and credentials. MGS is not scheduled.
- Starting 2026-09-07, process a bounded number of closed JST dates; newest complete calendar day first, then oldest pending dates. Each floor/date has its own durable success checkpoint. A failed date is retried on a later run, after dates that have not failed. Successful dates are skipped (late additions are picked up by reconciliation, see docs/data_quality/09_ingestion_plan.md).
- 2026-09-07 より前の抜けは、手動実行の `start_date` と `end_date` で期間を指定して埋める(1 回 1 日分)。定期実行は指定しない。
- The operational table is SQL-only; no source records, raw responses, URLs, identity or personal data are retained there. Started attempts with no terminal record are visible to monitoring.
- Jobs use a concurrency group, do not cancel an existing run, and cap each source/day execution. A failure on one date/source is recorded and the other source/dates can continue.
- The previous ML workflow remains unchanged and disabled by inactivity; do not run it concurrently with the independent ingestion.
- Existing product identity and tag mappings are unchanged. No MGS acquisition without usage permission.
- GitHub can disable scheduled workflows after inactivity; quality monitor checks ingestion workflow enablement and freshness, but an independent external heartbeat is still needed to detect both schedules being disabled.

## 2026-12-26 時点の制限（Disk IO 対応）
定期実行は 04:13 JST の毎日分だけで、1 回 1 日分。過去分の穴埋め（4 時間ごとの定期実行）と、main への push による実行は止めている。数日の負荷を確認してから広げる。

過去分の枠と再照合の設定は [docs/data_quality/09_ingestion_plan.md](../../docs/data_quality/09_ingestion_plan.md)。

## 失敗のあとすぐに再実行する
取り込みが失敗すると、同じ日が成功するか 4 時間たつまで、次の実行は何も取り込まずに終わる。原因を確認したうえですぐ再実行するときは、手動実行で `skip_failure_wait` を指定する（`gh workflow run fanza-ingest-daily.yml -f skip_failure_wait=true`）。ロック待ちと DB サイズの確認、書き込み失敗での停止は変わらない。定期実行では常に無効。
