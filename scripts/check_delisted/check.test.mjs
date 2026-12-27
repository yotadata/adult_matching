import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isListed, run } from './check.mjs';

const reply = (body, ok = true) => async () => ({ ok, status: ok ? 200 : 429, json: async () => body });
const keys = { apiId: 'a', affiliateId: 'b' };
const targets = (n) => Array.from({ length: n }, (_, i) => ({ id: i, external_id: `x${i}` }));

test('件数で掲載の有無を判定する', async () => {
  assert.equal(await isListed('x', { ...keys, fetchImpl: reply({ result: { status: 200, total_count: 1 } }) }), true);
  assert.equal(await isListed('x', { ...keys, fetchImpl: reply({ result: { status: 200, total_count: 0 } }) }), false);
});

test('API の異常は「見つからない」にしない', async () => {
  await assert.rejects(isListed('x', { ...keys, fetchImpl: reply({}, false) }));
  await assert.rejects(isListed('x', { ...keys, fetchImpl: reply({ result: { status: 400 } }) }));
});

test('欠けが多すぎる回は何も記録しない', async () => {
  const recorded = [];
  await assert.rejects(run({ targets: targets(100), check: async () => false, record: async (id) => recorded.push(id), gapMs: 0 }));
  assert.equal(recorded.length, 0);
});

test('途中で失敗したら打ち切り、それまでを記録する', async () => {
  const recorded = [];
  let n = 0;
  const r = await run({
    targets: targets(5),
    check: async () => { if (++n > 2) throw new Error('429'); return true; },
    record: async (id) => recorded.push(id),
    gapMs: 0,
  });
  assert.deepEqual(recorded, [0, 1]);
  assert.equal(r.completed, false);
});

test('前回欠けた作品の再確認は、割合に含めず記録する', async () => {
  const recorded = [];
  const suspects = targets(150).map((t) => ({ ...t, suspect: true }));
  await run({ targets: suspects, check: async () => false, record: async (id) => recorded.push(id), gapMs: 0 });
  assert.equal(recorded.length, 150);
});
