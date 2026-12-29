// test.sh から使う。本物の PostgREST に対して api.mjs を呼ぶ
import assert from 'node:assert/strict';
import { createApi } from './api.mjs';

const api = createApi(process.env.REST_URL);
assert.equal(await api.addDelivery(), 11);
assert.equal(await api.addDelivery(), 0);
const targets = await api.targets(10);
assert.deepEqual(targets.map((t) => [t.external_id, t.attempts]), [['soon001', 1], ['new001', 0], ['retry001', 1], ['old001', 0]]);
const [, t] = targets;
const code = { video_id: t.video_id, id_type: 'maker', value: 'NEW-001', source: 'fanza_page', source_url: 'https://example.test/w', checked_at: new Date().toISOString() };
await api.saveCode(code);
await api.saveCode(code);
await api.saveCheck({ video_id: t.video_id, status: 'ok', attempts: 1, checked_at: new Date().toISOString() });
await api.saveCheck({ video_id: targets[2].video_id, status: 'ok', attempts: 2, checked_at: new Date().toISOString() });
assert.deepEqual((await api.targets(10)).map((x) => x.external_id), ['soon001', 'old001']);
console.log('ok: REST から配信品番の追加、対象の取得、保存ができる');

// REST の打ち切りより長い関数は、関数に設定した制限時間があれば通る
const rpc = (name) => fetch(`${process.env.REST_URL}/rpc/${name}`, { method: 'POST' });
assert.equal((await rpc('slow_with_limit')).status, 200);
assert.match(await (await rpc('slow_without_limit')).text(), /57014/);
console.log('ok: 関数の制限時間が REST の呼び出しに効く');
