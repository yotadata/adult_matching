// MGS を発売日 1 日ずつ取り込み、結果を ingestion_ops.date_runs に残す。
// 成功の記録がある日は飛ばすので、途中で止まっても同じ指定で続きから実行できる。
// 接続先は psql の環境変数(PGHOST など)で渡す。run-days.sh から実行する。
import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { jstYesterday, shift, validDate } from '../data_quality/plan-days.mjs';

const start = process.env.INGEST_START_DATE;
const end = process.env.INGEST_END_DATE;
const maxDays = Number(process.env.MGS_MAX_DAYS || '1');
if (!validDate(start) || !validDate(end) || start > end || end > jstYesterday()) throw new Error('Invalid date range');
if (!Number.isInteger(maxDays) || maxDays < 1) throw new Error('Invalid MGS_MAX_DAYS');
const command = (process.env.MGS_INGEST_CMD || 'tsx scripts/ingest_mgs/index.ts').split(' ');

function sql(query, vars = {}) {
  const args = ['-X', '-qAt', '-v', 'ON_ERROR_STOP=1'];
  for (const [key, val] of Object.entries(vars)) args.push('-v', key + '=' + String(val));
  const r = spawnSync('psql', args, { input: query, encoding: 'utf8', timeout: 60000 });
  if (r.status !== 0) throw new Error('Database operation failed');
  return r.stdout.trim();
}

const history = JSON.parse(sql("SELECT coalesce(json_agg(x),'[]'::json) FROM (SELECT release_date, bool_or(status='success') AS done, count(*) FILTER (WHERE status='failed') AS failures FROM ingestion_ops.date_runs WHERE source='mgs' AND release_date BETWEEN :'start'::date AND :'end'::date GROUP BY 1) x;", { start, end }));
const byDay = new Map(history.map((x) => [x.release_date, x]));
const days = [];
for (let day = start; day <= end; day = shift(day, 1)) if (!byDay.get(day)?.done) days.push(day);
// 失敗した日は後ろに回し、1 日の不具合で先へ進めなくならないようにする
const failures = (day) => Number(byDay.get(day)?.failures ?? 0);
days.sort((a, b) => failures(a) - failures(b) || a.localeCompare(b));
const plan = days.slice(0, maxDays);
console.log(JSON.stringify({ remaining: days.length, planned: plan.length }));

function healthy() {
  const h = JSON.parse(sql(`SELECT json_build_object('lock_waiters',(SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND wait_event_type='Lock'),'database_bytes',pg_database_size(current_database()),'slow_queries',(SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND state='active' AND backend_type='client backend' AND query_start<now()-interval '60 seconds'));`));
  return h.lock_waiters === 0 && !(h.slow_queries > 0) && h.database_bytes < 6000000000;
}

const work = mkdtempSync(join(tmpdir(), 'mgs-days-'));
let consecutiveFailures = 0;
try {
  for (const day of plan) {
    if (!healthy()) { console.log(JSON.stringify({ status: 'paused_for_capacity' })); process.exitCode = 1; break; }
    const id = randomUUID();
    const journal = join(work, id + '.jsonl');
    sql("INSERT INTO ingestion_ops.date_runs(run_id,source,release_date,status,workflow_run_id) VALUES (:'id'::uuid,'mgs',:'day'::date,'started','local');", { id, day });
    const r = spawnSync(command[0], command.slice(1), {
      stdio: 'inherit', timeout: 60 * 60 * 1000,
      env: { ...process.env, GTE_RELEASE_DATE: day, LTE_RELEASE_DATE: day, INGEST_AUDIT_PATH: journal, DRY_RUN: '' },
    });
    let counts = null;
    try { counts = JSON.parse(readFileSync(journal, 'utf8').trim().split('\n').at(-1)).counts ?? null; } catch { /* 記録が無ければ失敗扱い */ }
    const success = r.status === 0 && counts !== null && counts.failure === 0 && counts.success === counts.fetched && !counts.incomplete;
    sql("UPDATE ingestion_ops.date_runs SET status=:'status',finished_at=now(),fetched=NULLIF(:'fetched','')::integer,succeeded=NULLIF(:'succeeded','')::integer,failed=NULLIF(:'failed','')::integer WHERE run_id=:'id'::uuid AND status='started';",
      { id, status: success ? 'success' : 'failed', fetched: counts?.fetched ?? '', succeeded: counts?.success ?? '', failed: counts?.failure ?? '' });
    console.log(JSON.stringify({ day, status: success ? 'success' : 'failed', counts }));
    consecutiveFailures = success ? 0 : consecutiveFailures + 1;
    if (!success) process.exitCode = 1;
    // 429/5xx(終了コード 3)はすぐ、それ以外は 2 日続けて失敗したら止める
    if (r.status === 3 || consecutiveFailures >= 2) { console.log(JSON.stringify({ status: 'stopped' })); break; }
  }
} finally {
  rmSync(work, { recursive: true, force: true });
}
