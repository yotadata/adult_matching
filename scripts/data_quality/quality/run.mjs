// 指標を計測して ingestion_ops に保存し、異常の発生と復旧を 1 回ずつ通知する。
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { DEFINITION_VERSION, GROUPS } from './metrics.mjs';
import { evaluate, message } from './evaluate.mjs';

const quote = (value) => `'${String(value).replaceAll("'", "''")}'`;
const jsonb = (value) => `${quote(JSON.stringify(value))}::jsonb`;
const TODAY = "(now() AT TIME ZONE 'Asia/Tokyo')::date";

// query(sql) は、結果が 1 行 1 列の SQL を実行してその文字列を返す。
export async function run({ query, notify, groups = GROUPS, log = console.log }) {
  const json = async (sql) => JSON.parse((await query(sql)) || 'null');
  if ((await query("SELECT to_regclass('ingestion_ops.quality_metrics') IS NOT NULL")) !== 't') {
    log('::warning::quality_metrics table is missing; the migration has not been applied');
    return { rows: [], failed: [] };
  }

  const rows = [];
  const failed = [];
  // 週次のグループは月曜(JST)か、直近 7 日に成功した値が無いときだけ計測する
  const monday = (await query("SELECT extract(isodow FROM now() AT TIME ZONE 'Asia/Tokyo')=1")) === 't';
  for (const group of groups) {
    if (group.weekly && !monday && (await query(`SELECT EXISTS (SELECT 1 FROM ingestion_ops.quality_metrics
        WHERE metric_id=${quote(group.metrics[0])} AND status='ok' AND measured_on > ${TODAY}-7)`)) === 't') continue;
    const started = Date.now();
    try {
      rows.push(...await json(`BEGIN READ ONLY; SET LOCAL statement_timeout='30s'; SET LOCAL lock_timeout='2s'; ${group.sql}; COMMIT;`));
    } catch {
      failed.push(group.name);
      for (const metric_id of group.metrics) {
        for (const source of group.sources) rows.push({ metric_id, source, status: 'failed', numerator: null, denominator: null, value: null });
      }
    }
    log(JSON.stringify({ group: group.name, ms: Date.now() - started, ok: !failed.includes(group.name) }));
  }

  // 同じ日の再実行は上書きする。ただし成功した値を失敗で置き換えない。
  await query(`INSERT INTO ingestion_ops.quality_metrics AS m
      (measured_on, metric_id, source, definition_version, status, numerator, denominator, value)
    SELECT ${TODAY}, x.metric_id, x.source, ${DEFINITION_VERSION}, x.status, x.numerator, x.denominator, x.value
    FROM jsonb_to_recordset(${jsonb(rows)}) x(metric_id text, source text, status text, numerator numeric, denominator numeric, value numeric)
    ON CONFLICT (measured_on, metric_id, source, definition_version) DO UPDATE
      SET status=excluded.status, numerator=excluded.numerator, denominator=excluded.denominator, value=excluded.value, measured_at=now()
      WHERE excluded.status<>'failed' OR m.status='failed'`);

  const baseline = await json(`SELECT coalesce(json_agg(b),'[]') FROM (
      SELECT DISTINCT ON (metric_id, source) metric_id, source, value FROM ingestion_ops.quality_metrics
      WHERE status='ok' AND definition_version=${DEFINITION_VERSION} AND measured_on <= ${TODAY}-7
      ORDER BY metric_id, source, measured_on DESC) b`);
  const states = jsonb(evaluate(rows, baseline));
  const record = 'x(metric_id text, source text, value numeric, breach boolean)';
  await query(`BEGIN;
    UPDATE ingestion_ops.quality_alerts a SET resolved_at=now()
      FROM jsonb_to_recordset(${states}) ${record}
      WHERE a.resolved_at IS NULL AND a.metric_id=x.metric_id AND a.source=x.source AND x.breach IS FALSE;
    INSERT INTO ingestion_ops.quality_alerts(metric_id, source, opened_value)
      SELECT x.metric_id, x.source, x.value FROM jsonb_to_recordset(${states}) ${record} WHERE x.breach
      ON CONFLICT (metric_id, source) WHERE resolved_at IS NULL DO NOTHING;
    COMMIT;`);

  const pending = await json(`SELECT json_build_object(
      'opened', coalesce((SELECT json_agg(a ORDER BY metric_id, source) FROM ingestion_ops.quality_alerts a WHERE open_notified_at IS NULL AND resolved_at IS NULL),'[]'),
      'resolved', coalesce((SELECT json_agg(a ORDER BY metric_id, source) FROM ingestion_ops.quality_alerts a WHERE resolved_at IS NOT NULL AND resolve_notified_at IS NULL AND open_notified_at IS NOT NULL),'[]'))`);
  if (pending.opened.length || pending.resolved.length) {
    // 送れたときだけ通知済みにする。失敗した分は次の実行で送る。
    if (await notify(pending)) {
      const ids = (list) => `ARRAY[${list.map((a) => Number(a.id)).join(',')}]::bigint[]`;
      await query(`UPDATE ingestion_ops.quality_alerts SET open_notified_at=now() WHERE id=ANY(${ids(pending.opened)});
        UPDATE ingestion_ops.quality_alerts SET resolve_notified_at=now() WHERE id=ANY(${ids(pending.resolved)})`);
    }
  }
  return { rows, failed, pending };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const db = process.env.REMOTE_DATABASE_URL;
  if (!db) throw new Error('Missing database connection');
  const query = async (sql) => {
    const r = spawnSync('psql', ['-X', db, '-qAt', '-v', 'ON_ERROR_STOP=1'], { input: sql + ';\n', encoding: 'utf8', timeout: 60000, maxBuffer: 4 * 1024 * 1024 });
    if (r.status !== 0) throw new Error('Database operation failed');
    return r.stdout.trim();
  };
  const webhook = process.env.DISCORD_WEBHOOK_URL;
  const link = process.env.GITHUB_RUN_ID ? `${process.env.GITHUB_SERVER_URL}/${process.env.GITHUB_REPOSITORY}/actions/runs/${process.env.GITHUB_RUN_ID}` : '';
  const notify = async (pending) => {
    console.log(message(pending));
    if (!webhook) return false;
    try {
      const res = await fetch(webhook, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ content: message(pending, link) }), signal: AbortSignal.timeout(15000) });
      return res.ok;
    } catch { return false; }
  };
  const { failed } = await run({ query, notify });
  if (failed.length) {
    console.error('::error::measurement failed: ' + failed.join(', '));
    process.exitCode = 1;
  }
}
