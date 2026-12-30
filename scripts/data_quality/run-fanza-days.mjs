import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { planDays, jstYesterday, START, validDate } from './plan-days.mjs';

const db = process.env.REMOTE_DATABASE_URL;
if (!db) throw new Error('Missing database connection');
const recovery = process.env.INGEST_RECOVERY === '1';
const guarded = process.env.INGEST_GUARD === '1';
// 手動実行だけで使う。直近の失敗による待ちを外す(ロック待ちと DB サイズの確認は残す)
const skipFailureWait = process.env.INGEST_SKIP_FAILURE_WAIT === 'true';
// 手動実行で過去の抜けを埋めるときだけ、対象期間の始まりを指定する
const start = process.env.INGEST_START_DATE || START;
const end = recovery ? '2026-12-18' : (process.env.INGEST_END_DATE || jstYesterday());
const maxDays = Number(process.env.INGEST_MAX_DAYS || '7');
const batchStart=Date.now();
if (!validDate(end) || end>jstYesterday()) throw new Error('Only closed JST calendar days allowed');
if (!validDate(start) || start>end) throw new Error('Invalid start date');
const root=process.cwd();
const journalDir='scripts/data_quality/.tmp';
mkdirSync(journalDir,{recursive:true,mode:0o700});
function sql(query, vars={}) {
  const args=['-X',db,'-qAt','-v','ON_ERROR_STOP=1'];
  for(const [key,val] of Object.entries(vars)) args.push('-v',key+'='+String(val));
  const r=spawnSync('psql',args,{input:query,encoding:'utf8',maxBuffer:2*1024*1024,timeout:60000});
  if(r.status!==0) throw new Error('Database operation failed');
  return r.stdout.trim();
}
const range={start,end};
// 列を追加するマイグレーションの適用前は、総件数を記録せず、再照合もしない
const hasTotals=sql("SELECT count(*) FROM information_schema.columns WHERE table_schema='ingestion_ops' AND table_name='date_runs' AND column_name IN ('source_total','kind');")==='2';
// 総件数を記録した成功が無い日(この仕組みの前に取り込んだ日)は、再照合の対象にする
const verified=hasTotals ? ', bool_or(source_total IS NOT NULL) AS verified' : '';
// 日時は JST の文字列で受け取り、日付の比較に使う
const completed=JSON.parse(sql("SELECT coalesce(json_agg(x),'[]'::json) FROM (SELECT source, release_date, to_char(max(finished_at) AT TIME ZONE 'Asia/Tokyo','YYYY-MM-DD\"T\"HH24:MI:SS') AS last_success"+verified+" FROM ingestion_ops.date_runs WHERE source IN ('FANZA','FANZA_AMATEUR') AND status='success' AND release_date>=:'start'::date AND release_date<=:'end'::date GROUP BY 1,2) x;",range));
// 未設定なら従来どおり(INGEST_MAX_DAYS の枠を新しい日から使う)
const optional=name=>process.env[name] ? Number(process.env[name]) : undefined;
const backlogDays=optional('INGEST_BACKLOG_DAYS');
const reconcileDays=optional('INGEST_RECONCILE_DAYS') ?? 0;
const reconcileFailures=hasTotals ? ", count(*) FILTER (WHERE kind='reconcile') AS reconcile_count" : '';
const failures=JSON.parse(sql("SELECT coalesce(json_agg(x),'[]'::json) FROM (SELECT source, release_date, count(*) AS count"+reconcileFailures+" FROM ingestion_ops.date_runs WHERE source IN ('FANZA','FANZA_AMATEUR') AND status='failed' AND release_date>=:'start'::date AND release_date<=:'end'::date GROUP BY 1,2) x;",range));
// 再照合が途中で終わった日は、タグや出演者が欠けた作品が残り得るので、次は全件を書き直す
const unfinished=hasTotals ? JSON.parse(sql("SELECT coalesce(json_agg(x),'[]'::json) FROM (SELECT DISTINCT source, release_date FROM ingestion_ops.date_runs r WHERE r.source IN ('FANZA','FANZA_AMATEUR') AND r.kind='reconcile' AND r.status<>'success' AND NOT EXISTS (SELECT 1 FROM ingestion_ops.date_runs s WHERE s.source=r.source AND s.release_date=r.release_date AND s.status='success' AND s.started_at>r.started_at)) x;")) : [];
const plan=planDays({start,end,maxDays,completed,backlogDays,reconcileDays:hasTotals?reconcileDays:0,failures});
console.log(JSON.stringify({planned:plan.length,days:new Set(plan.map(x=>x.day)).size,through:end}));
let failed=0;
const pause=ms=>new Promise(r=>setTimeout(r,ms));
function safeToStart() {
  const health=JSON.parse(sql(`SELECT json_build_object('lock_waiters',(SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND wait_event_type='Lock'),'database_bytes',pg_database_size(current_database()),'slow_queries',(SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND state='active' AND backend_type='client backend' AND query_start<now()-interval '60 seconds'),'recent_failure',EXISTS (SELECT 1 FROM ingestion_ops.date_runs r WHERE r.status='failed' AND r.source IN ('FANZA','FANZA_AMATEUR') AND r.finished_at>now()-interval '4 hours' AND NOT EXISTS (SELECT 1 FROM ingestion_ops.date_runs s WHERE s.source=r.source AND s.release_date=r.release_date AND s.status='success' AND s.finished_at>r.finished_at)));`));
  return health.lock_waiters===0 && !(health.slow_queries>0) && health.database_bytes<6000000000 && (skipFailureWait || !health.recent_failure);
}
for(const {source,day,kind='ingest'} of plan) {
  if(guarded && (Date.now()-batchStart>105*60*1000 || !safeToStart())) {
    console.log(JSON.stringify({status:'paused_for_capacity_or_recent_failure'}));
    break;
  }
  const id=randomUUID();
  const journal=journalDir+'/daily-'+id+'.jsonl';
  const floor=source==='FANZA'?'videoa':'videoc';
  const vars={id,source,day,workflow:process.env.GITHUB_RUN_ID||'local'};
  sql(hasTotals
    ? "INSERT INTO ingestion_ops.date_runs(run_id,source,release_date,status,workflow_run_id,kind) VALUES (:'id'::uuid,:'source',:'day'::date,'started',:'workflow',:'kind');"
    : "INSERT INTO ingestion_ops.date_runs(run_id,source,release_date,status,workflow_run_id) VALUES (:'id'::uuid,:'source',:'day'::date,'started',:'workflow');",{...vars,kind});
  let counts=null, success=false, journalState='not_read', containerExit=null;
  try {
    // Create the journal as the host runner, before root inside Docker appends to it.
    // Otherwise the container creates a root-owned 0600 file that the runner cannot read.
    writeFileSync(resolve(root,journal),'',{flag:'wx',mode:0o600});
    const container='fanza-day-'+id;
    const args=['run','--rm','--name',container,'--env-file','docker/env/prd.ci.env','--env','GTE_RELEASE_DATE='+day,'--env','LTE_RELEASE_DATE='+day,'--env','FLOOR='+floor,'--env','RANKING_ONLY=false','--env','RECONCILE='+(kind==='reconcile' && !unfinished.some(x=>x.source===source && x.release_date===day)?'1':'0'),'--env','INGEST_GUARD='+(guarded?'1':'0'),'--env','INGEST_AUDIT_PATH='+journal,'-v',root+':/workspace','-w','/workspace','adult-matching-ingest-fanza:daily'];
    const r=spawnSync('docker',args,{stdio:['ignore','ignore','ignore'],timeout:30*60*1000});
    containerExit=r.status;
    if(r.status!==0) spawnSync('docker',['rm','-f',container],{stdio:'ignore',timeout:30000});
    try {
      const records=readFileSync(resolve(root,journal),'utf8').trim().split('\n').map(JSON.parse);
      const last=records.at(-1);
      journalState=last?.source===source && last?.mode==='ingest' ? (last.status==='failed' ? 'ingest_failed' : last.status==='started' ? 'incomplete' : 'invalid') : 'invalid';
      if(last?.source===source && last?.mode==='ingest' && last.counts && ['success','failed'].includes(last.status) &&
          ['fetched','success','failure'].every(k=>Number.isSafeInteger(last.counts[k])&&last.counts[k]>=0)) {
        journalState='terminal_counts';
        counts=last.counts;
        success=r.status===0 && last.status==='success' && counts.failure===0 && counts.success===counts.fetched && !counts.incomplete && !(counts.fetched<counts.total);
      }
    } catch (error) {
      journalState=error?.code==='EACCES' ? 'unreadable' : error?.code==='ENOENT' ? 'missing' : 'invalid';
    }
    const total=hasTotals ? ",source_total=NULLIF(:'total','')::integer" : '';
    sql("UPDATE ingestion_ops.date_runs SET status=:'status',finished_at=now(),fetched=NULLIF(:'fetched','')::integer,succeeded=NULLIF(:'succeeded','')::integer,failed=NULLIF(:'failed','')::integer"+total+" WHERE run_id=:'id'::uuid AND status='started';",{...vars,status:success?'success':'failed',fetched:counts?.fetched??'',succeeded:counts?.success??'',failed:counts?.failure??'',total:counts?.total??''});
    console.log(JSON.stringify({source,day,kind,status:success?'success':'failed',counts,journalState,containerExit}));
  } finally { rmSync(resolve(root,journal),{force:true}); }
  if(!success) { failed++; if(guarded) break; }
  if(guarded) await pause(15000);
}
if(failed) process.exitCode=1;
