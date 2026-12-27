import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { auditRun, syncLinkedFlag } from './ingestion.ts';
import { evaluateReport } from './check-report.mjs';

test('aggregate journal records success and failure without payload/error text', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'dq-'));
  const old = process.env.INGEST_AUDIT_PATH;
  process.env.INGEST_AUDIT_PATH = join(dir, 'runs.jsonl');
  try {
    await auditRun('test', 'ingest', async () => ({ success: 2, failure: 0, fetched: 2 }));
    await assert.rejects(auditRun('test', 'ingest', async () => ({ success: 1, failure: 1, fetched: 2 })));
    await assert.rejects(auditRun('test', 'ingest', async () => { throw new Error('do-not-log'); }));
    await assert.rejects(auditRun('test', 'ingest', async () => ({ success: 1, failure: 0, fetched: 1, incomplete: true })));
    const raw = readFileSync(process.env.INGEST_AUDIT_PATH, 'utf8');
    const rows = raw.trim().split('\n').map(JSON.parse);
    assert.deepEqual(rows.map(x => x.status), ['started','success','started','failed','started','failed','started','failed']);
    assert.equal(rows[0].run_id, rows[1].run_id);
    assert.ok(!raw.includes('do-not-log'));
  } finally {
    if (old === undefined) delete process.env.INGEST_AUDIT_PATH; else process.env.INGEST_AUDIT_PATH = old;
    rmSync(dir, {recursive: true, force: true});
  }
});
test('flag sync requires successful persisted relation query and update', async () => {
  let writes = 0;
  const mock = (count, readError, writeError) => ({ from(table) {
    if (table === 'video_performers') return { select() {return {eq: async () => ({count,error:readError})}} };
    return {update(payload) {assert.deepEqual(payload,{has_performer:true}); writes++; return {eq: async () => ({error:writeError})}}};
  }});
  assert.equal(await syncLinkedFlag(mock(1,null,null),'id'),true);
  assert.equal(await syncLinkedFlag(mock(0,null,null),'id'),true);
  assert.equal(writes,1);
  assert.equal(await syncLinkedFlag(mock(null,{},null),'id'),false);
  assert.equal(await syncLinkedFlag(mock(1,null,{}),'id'),false);
});
test('monitor fails on drift or missing source; stale timestamps warn', () => {
  const now = Date.parse('2026-12-20T00:00:00Z');
  const report = {observed_at:new Date(now).toISOString(),sources:['FANZA','FANZA_AMATEUR','mgs'].map(source=>({source,total:1,mismatches:0,last_created:'2026-06-20'})),ranking:[]};
  assert.equal(evaluateReport(report,now).errors.length,0);
  assert.equal(evaluateReport(report,now).warnings.length,5);
  report.sources[0].mismatches=1;
  assert.equal(evaluateReport(report,now).errors.length,1);
  report.sources.pop();
  assert.equal(evaluateReport(report,now).errors.length,2);
});
