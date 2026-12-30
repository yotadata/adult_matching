import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

test('runner precreates private writable journal and records terminal counts', () => {
  const dir=mkdtempSync(join(tmpdir(),'ingest-journal-'));
  try {
    const bin=join(dir,'bin'); mkdirSync(bin);
    writeFileSync(join(bin,'psql'), '#!/bin/sh\ncat >/dev/null\nprintf "[]\\n"\n', {mode:0o700});
    writeFileSync(join(bin,'docker'), `#!/bin/sh
[ "$1" = rm ] && exit 0
for arg in "$@"; do
 case "$arg" in
 INGEST_AUDIT_PATH=*) journal=\${arg#*=} ;;
 FLOOR=videoa) source=FANZA ;;
 FLOOR=videoc) source=FANZA_AMATEUR ;;
 esac
done
[ "$(stat -c '%a' "$journal")" = 600 ] || exit 42
[ "$(stat -c '%u' "$journal")" = "$(id -u)" ] || exit 42
printf '{"source":"%s","mode":"ingest","status":"success","counts":{"fetched":2,"success":2,"failure":0}}\\n' "$source" >> "$journal"
`,{mode:0o700});
    const script=fileURLToPath(new URL('./run-fanza-days.mjs',import.meta.url));
    const run=spawnSync(process.execPath,[script],{cwd:dir,encoding:'utf8',env:{...process.env,PATH:bin+':'+process.env.PATH,REMOTE_DATABASE_URL:'mock',INGEST_END_DATE:'2026-09-07',INGEST_MAX_DAYS:'1',INGEST_GUARD:'0',INGEST_RECOVERY:'0'}});
    assert.equal(run.status,0,run.stderr+run.stdout);
    const rows=run.stdout.trim().split('\n').map(JSON.parse);
    assert.equal(rows.length,3);
    for(const row of rows.slice(1)) {
      assert.equal(row.status,'success');
      assert.equal(row.journalState,'terminal_counts');
      assert.equal(row.containerExit,0);
      assert.equal(row.counts.fetched,2);
    }
  } finally { rmSync(dir,{recursive:true,force:true}); }
});

// A blocked production guard must not launch a Docker process or mark a date done.
test('guard pauses before starting any date when the database is busy',()=>{
  const dir=mkdtempSync(join(tmpdir(),'ingest-lock-'));
  try {
    const bin=join(dir,'bin'); mkdirSync(bin);
    writeFileSync(join(bin,'psql'), `#!/bin/sh
q=$(cat)
case "$q" in
 *json_build_object*) printf '{"lock_waiters":1,"database_bytes":1000,"recent_failure":false}\\n';;
 *SELECT*) printf '[]\\n';;
 *) exit 42;;
esac
`,{mode:0o700});
    writeFileSync(join(bin,'docker'),'#!/bin/sh\\ntouch unexpected-docker\\nexit 42\\n',{mode:0o700});
    const script=fileURLToPath(new URL('./run-fanza-days.mjs',import.meta.url));
    const run=spawnSync(process.execPath,[script],{cwd:dir,encoding:'utf8',env:{...process.env,PATH:bin+':'+process.env.PATH,REMOTE_DATABASE_URL:'mock',INGEST_END_DATE:'2026-09-07',INGEST_MAX_DAYS:'1',INGEST_GUARD:'1',INGEST_RECOVERY:'0'}});
    assert.equal(run.status,0,run.stderr+run.stdout);
    const rows=run.stdout.trim().split('\n').map(JSON.parse);
    assert.equal(rows.length,2);
    assert.equal(rows[1].status,'paused_for_capacity_or_recent_failure');
  } finally {rmSync(dir,{recursive:true,force:true});}
});

test('skip_failure_wait ignores only the recent failure, not lock waiters',()=>{
  // ワークフローの env を引き継ぐので、値は毎回明示する。定期実行は 'false' を渡す
  for(const [skip,waiters,paused] of [['true',0,false],['true',1,true],['false',0,true],['',0,true]]) {
    const dir=mkdtempSync(join(tmpdir(),'ingest-skip-'));
    try {
      const bin=join(dir,'bin'); mkdirSync(bin);
      writeFileSync(join(bin,'psql'), `#!/bin/sh
q=$(cat)
case "$q" in
 *json_build_object*) printf '{"lock_waiters":${waiters},"database_bytes":1000,"recent_failure":true}\\n';;
 *SELECT*) printf '[]\\n';;
esac
`,{mode:0o700});
      writeFileSync(join(bin,'docker'),'#!/bin/sh\nexit 1\n',{mode:0o700});
      const script=fileURLToPath(new URL('./run-fanza-days.mjs',import.meta.url));
      const run=spawnSync(process.execPath,[script],{cwd:dir,encoding:'utf8',env:{...process.env,PATH:bin+':'+process.env.PATH,REMOTE_DATABASE_URL:'mock',INGEST_END_DATE:'2026-09-07',INGEST_MAX_DAYS:'1',INGEST_GUARD:'1',INGEST_RECOVERY:'0',INGEST_SKIP_FAILURE_WAIT:skip}});
      assert.equal(run.stdout.includes('paused_for_capacity_or_recent_failure'),paused,run.stdout+run.stderr);
      assert.equal(run.stdout.includes('"source":"FANZA"'),!paused);
    } finally {rmSync(dir,{recursive:true,force:true});}
  }
});

test('reconciliation adds missing works only, but rewrites all after an unfinished one',()=>{
  for(const [unfinished,flag] of [['[]','1'],['[{"source":"FANZA","release_date":"2026-09-07"}]','0']]) {
    const dir=mkdtempSync(join(tmpdir(),'ingest-reconcile-'));
    try {
      const bin=join(dir,'bin'); mkdirSync(bin);
      const done=JSON.stringify([{source:'FANZA',release_date:'2026-09-07',last_success:'2026-12-01T00:00:00',verified:false},{source:'FANZA_AMATEUR',release_date:'2026-09-07',last_success:'2026-12-01T00:00:00',verified:true}]);
      writeFileSync(join(bin,'psql'), `#!/bin/sh
q=$(cat)
case "$q" in
 *information_schema*) echo 2;;
 *"SELECT DISTINCT"*) printf '%s\\n' '${unfinished}';;
 *bool_or*) printf '%s\\n' '${done}';;
 *SELECT*) echo '[]';;
esac
`,{mode:0o700});
      writeFileSync(join(bin,'docker'),`#!/bin/sh
for arg in "$@"; do
 case "$arg" in
 INGEST_AUDIT_PATH=*) journal=\${arg#*=} ;;
 RECONCILE=*) echo "$arg" >> flags ;;
 esac
done
printf '{"source":"FANZA","mode":"ingest","status":"success","counts":{"fetched":2,"success":2,"failure":0,"total":3}}\\n' >> "$journal"
`,{mode:0o700});
      const script=fileURLToPath(new URL('./run-fanza-days.mjs',import.meta.url));
      const run=spawnSync(process.execPath,[script],{cwd:dir,encoding:'utf8',env:{...process.env,PATH:bin+':'+process.env.PATH,REMOTE_DATABASE_URL:'mock',INGEST_END_DATE:'2026-09-07',INGEST_MAX_DAYS:'1',INGEST_GUARD:'0',INGEST_RECOVERY:'0',INGEST_RECONCILE_DAYS:'1'}});
      assert.equal(readFileSync(join(dir,'flags'),'utf8').trim(),'RECONCILE='+flag);
      // 取得元の総件数に届かなければ成功にしない
      assert.equal(JSON.parse(run.stdout.trim().split('\n').at(-1)).status,'failed');
    } finally {rmSync(dir,{recursive:true,force:true});}
  }
});

test('a date range limits the plan to days before the daily start',()=>{
  for(const [start,end,ok] of [['2025-05-01','2025-05-02',true],['2025-05-03','2025-05-02',false],['2025-5-1','2025-05-02',false]]) {
    const dir=mkdtempSync(join(tmpdir(),'ingest-range-'));
    try {
      const bin=join(dir,'bin'); mkdirSync(bin);
      writeFileSync(join(bin,'psql'), '#!/bin/sh\necho "$*" >> psql-args\ncat >/dev/null\nprintf "[]\\n"\n', {mode:0o700});
      writeFileSync(join(bin,'docker'),'#!/bin/sh\nexit 1\n',{mode:0o700});
      const script=fileURLToPath(new URL('./run-fanza-days.mjs',import.meta.url));
      const run=spawnSync(process.execPath,[script],{cwd:dir,encoding:'utf8',env:{...process.env,PATH:bin+':'+process.env.PATH,REMOTE_DATABASE_URL:'mock',INGEST_START_DATE:start,INGEST_END_DATE:end,INGEST_MAX_DAYS:'2',INGEST_GUARD:'0',INGEST_RECOVERY:'0',INGEST_RECONCILE_DAYS:'0'}});
      if(!ok) { assert.notEqual(run.status,0); assert.equal(run.stdout,''); continue; }
      const rows=run.stdout.trim().split('\n').map(JSON.parse);
      assert.deepEqual(rows[0],{planned:4,days:2,through:'2025-05-02'},run.stderr);
      assert.deepEqual([...new Set(rows.slice(1).map(x=>x.day))],['2025-05-02','2025-05-01']);
      // 成功と失敗の記録も、指定した期間で読む
      assert.match(readFileSync(join(dir,'psql-args'),'utf8'),/-v start=2025-05-01 -v end=2025-05-02/);
    } finally {rmSync(dir,{recursive:true,force:true});}
  }
});

// MGS の行が混ざると、FANZA の再照合の枠と過去分の順序が崩れる
test('every journal query reads only FANZA sources',()=>{
  const dir=mkdtempSync(join(tmpdir(),'ingest-sources-'));
  try {
    const bin=join(dir,'bin'); mkdirSync(bin);
    writeFileSync(join(bin,'psql'), `#!/bin/sh
q=$(cat)
printf '%s\\n' "$q" >> "${dir}/queries"
case "$q" in
 *information_schema*) printf '2\\n';;
 *json_build_object*) printf '{"lock_waiters":1,"database_bytes":1000,"recent_failure":false}\\n';;
 *) printf '[]\\n';;
esac
`,{mode:0o700});
    const script=fileURLToPath(new URL('./run-fanza-days.mjs',import.meta.url));
    const run=spawnSync(process.execPath,[script],{cwd:dir,encoding:'utf8',env:{...process.env,PATH:bin+':'+process.env.PATH,REMOTE_DATABASE_URL:'mock',INGEST_END_DATE:'2026-09-07',INGEST_MAX_DAYS:'1',INGEST_GUARD:'1',INGEST_RECOVERY:'0'}});
    assert.equal(run.status,0,run.stderr+run.stdout);
    const reads=readFileSync(join(dir,'queries'),'utf8').split('\n').filter(q=>q.includes('FROM ingestion_ops.date_runs'));
    assert.equal(reads.length,4);
    for(const q of reads) assert.match(q,/source IN \('FANZA','FANZA_AMATEUR'\)/);
  } finally { rmSync(dir,{recursive:true,force:true}); }
});
