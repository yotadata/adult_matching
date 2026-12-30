import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

const script = fileURLToPath(new URL('./run-days.mjs', import.meta.url));

// psql と取り込みを偽物にする。exitFor は日付ごとの終了コード。
function run(history, exitFor, env = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'mgs-runner-'));
  try {
    mkdirSync(join(dir, 'bin'));
    writeFileSync(join(dir, 'history.json'), JSON.stringify(history));
    writeFileSync(join(dir, 'bin/psql'), `#!/bin/sh
q=$(cat)
case "$q" in
 *json_agg*) cat "${dir}/history.json" ;;
 *json_build_object*) printf '{"lock_waiters":0,"slow_queries":0,"database_bytes":1}\\n' ;;
 *) echo "$@" >> "${dir}/writes" ;;
esac
`, { mode: 0o700 });
    writeFileSync(join(dir, 'ingest.cjs'), `const fs=require('node:fs');
const code=(${JSON.stringify(exitFor)})[process.env.GTE_RELEASE_DATE]??0;
fs.appendFileSync(process.env.INGEST_AUDIT_PATH,JSON.stringify({counts:{success:2,failure:code?1:0,fetched:2+(code?1:0)}})+'\\n');
process.exit(code);`);
    const r = spawnSync(process.execPath, [script], { encoding: 'utf8', env: {
      ...process.env, PATH: join(dir, 'bin') + ':' + process.env.PATH, MGS_INGEST_CMD: `${process.execPath} ${join(dir, 'ingest.cjs')}`,
      INGEST_START_DATE: '2026-06-13', INGEST_END_DATE: '2026-06-17', MGS_MAX_DAYS: '5', ...env,
    } });
    const rows = r.stdout.trim().split('\n').map(JSON.parse);
    let writes = '';
    try { writes = readFileSync(join(dir, 'writes'), 'utf8'); } catch { /* 書き込みなし */ }
    return { code: r.status, rows, days: rows.filter((x) => x.day).map((x) => `${x.day}:${x.status}`), writes };
  } finally { rmSync(dir, { recursive: true, force: true }); }
}

test('成功した日は飛ばし、失敗した日は後ろに回す', () => {
  const r = run([{ release_date: '2026-06-13', done: true, failures: 0 }, { release_date: '2026-06-14', done: false, failures: 1 }], {});
  assert.equal(r.code, 0);
  assert.deepEqual(r.days, ['2026-06-15:success', '2026-06-16:success', '2026-06-17:success', '2026-06-14:success']);
  assert.match(r.writes, /status=success/);
});

test('2 日続けて失敗したら止める', () => {
  const r = run([], { '2026-06-13': 1, '2026-06-14': 1 });
  assert.equal(r.code, 1);
  assert.deepEqual(r.days, ['2026-06-13:failed', '2026-06-14:failed']);
  assert.match(r.writes, /status=failed/);
});

test('429 や 5xx の終了コードではすぐ止める', () => {
  const r = run([], { '2026-06-13': 3 });
  assert.deepEqual(r.days, ['2026-06-13:failed']);
  assert.equal(r.rows.at(-1).status, 'stopped');
});
