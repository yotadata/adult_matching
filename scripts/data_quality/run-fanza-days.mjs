import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { planDays, jstYesterday, START, validDate } from './plan-days.mjs';

const db = process.env.REMOTE_DATABASE_URL;
if (!db) throw new Error('Missing database connection');
const end = process.env.INGEST_END_DATE || jstYesterday();
const maxDays = Number(process.env.INGEST_MAX_DAYS || '7');
if (!validDate(end) || end>jstYesterday()) throw new Error('Only closed JST calendar days allowed');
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
const completed=JSON.parse(sql("SELECT coalesce(json_agg(x),'[]'::json) FROM (SELECT DISTINCT source, release_date FROM ingestion_ops.date_runs WHERE status='success' AND release_date>=:'start'::date AND release_date<=:'end'::date) x;",{start:START,end}));
const plan=planDays({end,maxDays,completed});
console.log(JSON.stringify({planned:plan.length,days:new Set(plan.map(x=>x.day)).size,through:end}));
let failed=0;
for(const {source,day} of plan) {
  const id=randomUUID();
  const journal=journalDir+'/daily-'+id+'.jsonl';
  const floor=source==='FANZA'?'videoa':'videoc';
  const vars={id,source,day,workflow:process.env.GITHUB_RUN_ID||'local'};
  sql("INSERT INTO ingestion_ops.date_runs(run_id,source,release_date,status,workflow_run_id) VALUES (:'id'::uuid,:'source',:'day'::date,'started',:'workflow');",vars);
  let counts=null, success=false, journalState='not_read', containerExit=null;
  try {
    // Create the journal as the host runner, before root inside Docker appends to it.
    // Otherwise the container creates a root-owned 0600 file that the runner cannot read.
    writeFileSync(resolve(root,journal),'',{flag:'wx',mode:0o600});
    const container='fanza-day-'+id;
    const args=['run','--rm','--name',container,'--env-file','docker/env/prd.ci.env','--env','GTE_RELEASE_DATE='+day,'--env','LTE_RELEASE_DATE='+day,'--env','FLOOR='+floor,'--env','RANKING_ONLY=false','--env','INGEST_AUDIT_PATH='+journal,'-v',root+':/workspace','-w','/workspace','adult-matching-ingest-fanza:daily'];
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
        success=r.status===0 && last.status==='success' && counts.failure===0 && counts.success===counts.fetched && !counts.incomplete;
      }
    } catch (error) {
      journalState=error?.code==='EACCES' ? 'unreadable' : error?.code==='ENOENT' ? 'missing' : 'invalid';
    }
    sql("UPDATE ingestion_ops.date_runs SET status=:'status',finished_at=now(),fetched=NULLIF(:'fetched','')::integer,succeeded=NULLIF(:'succeeded','')::integer,failed=NULLIF(:'failed','')::integer WHERE run_id=:'id'::uuid AND status='started';",{...vars,status:success?'success':'failed',fetched:counts?.fetched??'',succeeded:counts?.success??'',failed:counts?.failure??''});
    console.log(JSON.stringify({source,day,status:success?'success':'failed',counts,journalState,containerExit}));
  } finally { rmSync(resolve(root,journal),{force:true}); }
  if(!success) failed++;
}
if(failed) process.exitCode=1;
