// 使い捨ての Postgres で、計測・保存・異常の通知と復旧を確認する(データはすべて合成)。
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { run } from './run.mjs';
import { GROUPS } from './metrics.mjs';

const pg = createRequire('/opt/test/package.json')('pg');
const client = new pg.Client({ connectionString: process.env.DATABASE_URL });
const query = async (sql) => {
  try {
    const result = [await client.query(sql)].flat();
    const last = result.findLast((r) => r.command === 'SELECT');
    const value = last?.rows[0] ? Object.values(last.rows[0])[0] : null;
    if (value === null) return '';
    if (typeof value === 'boolean') return value ? 't' : 'f';
    return typeof value === 'object' ? JSON.stringify(value) : String(value);
  } catch (error) {
    await client.query('ROLLBACK');
    throw error;
  }
};
const sent = [];
let deliver = true;
const notify = async (pending) => { if (deliver) sent.push(pending); return deliver; };
const measure = (options = {}) => run({ query, notify, log: () => {}, ...options });
const value = (result, metric, source) => result.rows.find((r) => r.metric_id === metric && r.source === source);
const names = (list) => list.map((a) => `${a.metric_id}:${a.source}`);
const sql = (text) => client.query(text);

before(async () => { await client.connect(); });
after(async () => { await client.end(); });

test('empty data is reported as no target or not measured, not as zero', async () => {
  const result = await measure();
  assert.deepEqual(result.failed, []);
  assert.equal(value(result, 'K1', 'mgs').status, 'no_target');
  assert.equal(value(result, 'E1', 'FANZA').status, 'no_target');
  assert.equal(value(result, 'C3', 'mgs').status, 'not_measured');
  assert.equal(value(result, 'C1', 'mgs').status, 'not_measured');
  assert.deepEqual(value(result, 'R1_flag', 'all'), { metric_id: 'R1_flag', source: 'all', status: 'ok', numerator: 0, denominator: null, value: 0 });
  assert.equal(value(result, 'F1', 'FANZA').value, 0);
});

test('rerunning on the same day does not duplicate rows or alerts', async () => {
  const count = async () => [await query('SELECT count(*) FROM ingestion_ops.quality_metrics'), await query('SELECT count(*) FROM ingestion_ops.quality_alerts')];
  const first = await count();
  const notified = sent.length;
  await measure();
  assert.deepEqual(await count(), first);
  assert.equal(sent.length, notified);
});

test('per source values: supply, backlog, required fields, fill rate drop and integrity', async () => {
  await sql(`
    INSERT INTO ingestion_ops.date_runs(run_id,source,release_date,status,finished_at,fetched,succeeded,failed)
      SELECT gen_random_uuid(),'FANZA',d::date,'success',((d::date+1)::timestamp AT TIME ZONE 'Asia/Tokyo')+interval '5 hours',1,1,0
      FROM generate_series(date '2026-09-07', (now() AT TIME ZONE 'Asia/Tokyo')::date-1, interval '1 day') d;
    INSERT INTO videos(external_id,title,source,product_released_at,thumbnail_url,product_url,price,image_urls,sample_video_url,duration_seconds,created_at)
      SELECT 'a'||i,'t','FANZA',now(),'u','u',1,'{u}','u',60, now()-CASE WHEN i<=10 THEN interval '3 days' ELSE interval '20 days' END
      FROM generate_series(1,20) i;
    UPDATE videos SET price=NULL WHERE external_id IN ('a1','a2','a3');
    UPDATE videos SET thumbnail_url='' WHERE external_id='a4';
    INSERT INTO video_embeddings SELECT id FROM videos WHERE external_id<>'a1';
    INSERT INTO video_performers VALUES (1,1);
  `);
  const result = await measure();
  assert.deepEqual(result.failed, []);
  assert.equal(value(result, 'C1', 'FANZA').value, 0);
  assert.equal(value(result, 'F2', 'FANZA').value, 0);
  assert.equal(value(result, 'F1', 'FANZA').value, 1);
  assert.equal(value(result, 'F1', 'FANZA_AMATEUR').value, 0);
  assert.ok(value(result, 'C1', 'FANZA_AMATEUR').value > 0);
  assert.deepEqual([value(result, 'K1', 'FANZA').numerator, value(result, 'K1', 'FANZA').denominator], [1, 20]);
  assert.equal(value(result, 'K2_price', 'FANZA').value, 30);
  assert.equal(value(result, 'E1', 'FANZA').value, 0.95);
  // 紐づけはあるが並び順の表に無い。週次の項目は直近の成功があるので、この日は計測しない(月曜を除く)
  assert.equal(value(result, 'R1_flag', 'all').value, 1);
  assert.equal(value(result, 'R1_performer_order', 'all').value, 1);
});

test('recovery is notified once, and an undelivered notification is retried', async () => {
  await sql('DELETE FROM video_performers; UPDATE videos SET price=1, thumbnail_url=\'u\'');
  deliver = false;
  const before = sent.length;
  await measure();
  assert.equal(sent.length, before);
  deliver = true;
  await measure();
  // 未処理日の復旧は前のテストの実行で通知済み。どれも 1 回だけ通知される。
  const resolved = sent.flatMap((p) => names(p.resolved));
  for (const key of ['R1_flag:all', 'R1_performer_order:all', 'K1:FANZA', 'K2_price:FANZA', 'C1:FANZA', 'F1:FANZA']) {
    assert.equal(resolved.filter((r) => r === key).length, 1, key);
  }
  const again = sent.length;
  await measure();
  assert.equal(sent.length, again);
});

test('a failed group is recorded as failed, keeps earlier values, and leaves alerts open', async () => {
  const open = () => query("SELECT count(*) FROM ingestion_ops.quality_alerts WHERE metric_id='E1' AND resolved_at IS NULL");
  await sql('DELETE FROM video_embeddings');
  await measure();
  assert.equal(await open(), '1');
  const broken = GROUPS.map((g) => (g.name === 'embeddings' ? { ...g, sql: 'SELECT 1/0' } : g));
  const result = await measure({ groups: broken });
  assert.deepEqual(result.failed, ['embeddings']);
  assert.equal(value(result, 'E1', 'FANZA').status, 'failed');
  assert.equal(await open(), '1');
  assert.equal(await query("SELECT status FROM ingestion_ops.quality_metrics WHERE metric_id='E1' AND source='FANZA'"), 'ok');
});

test('weekly checks run when no value exists for the last 7 days', async () => {
  await sql("DELETE FROM ingestion_ops.quality_metrics WHERE metric_id='R1_tag_order'; INSERT INTO video_tags VALUES (1,1)");
  assert.equal(value(await measure(), 'R1_tag_order', 'all').value, 1);
});

test('a drop in ranking resolution is compared with the value from a week earlier', async () => {
  await sql(`INSERT INTO fanza_rankings SELECT 'fanza_videoa', i, CASE WHEN i<=8 THEN 1 END FROM generate_series(1,10) i;
    INSERT INTO ingestion_ops.quality_metrics(measured_on,metric_id,source,definition_version,status,numerator,denominator,value)
    VALUES ((now() AT TIME ZONE 'Asia/Tokyo')::date-8,'C2','fanza_videoa',1,'ok',9,10,0.9)`);
  await measure();
  assert.ok(names(sent.at(-1).opened).includes('C2:fanza_videoa'));
});
