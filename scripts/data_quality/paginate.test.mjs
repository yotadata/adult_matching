import { test } from 'node:test';
import assert from 'node:assert/strict';
import { paginate } from './paginate.ts';

const run = async (pages) => {
  const handled = [];
  const result = await paginate({
    pageSize: 2,
    fetchPage: async (offset) => pages[(offset - 1) / 2] ?? { items: [], total_count: pages[0].total_count },
    handlePage: async (items) => { handled.push(...items); },
    idOf: (item) => item,
  });
  return { ...result, handled };
};

test('all pages are read', async () => {
  const r = await run([{ total_count: 3, items: ['a', 'b'] }, { total_count: 3, items: ['c'] }]);
  assert.deepEqual([r.complete, r.fetched, r.total], [true, 3, 3]);
});
test('a zero result is complete', async () => {
  assert.equal((await run([{ total_count: 0, items: [] }])).complete, true);
});
test('an empty page before the end is incomplete', async () => {
  const r = await run([{ total_count: 5, items: ['a', 'b'] }]);
  assert.deepEqual([r.complete, r.unique, r.total], [false, 2, 5]);
});
test('a shifted list that repeats one item and drops another is incomplete', async () => {
  const r = await run([{ total_count: 4, items: ['a', 'b'] }, { total_count: 4, items: ['b', 'c'] }]);
  assert.deepEqual([r.complete, r.fetched, r.unique], [false, 4, 3]);
});
test('a failing page rejects', async () => {
  await assert.rejects(paginate({ fetchPage: async () => { throw new Error('x'); }, handlePage: async () => {}, idOf: (i) => i }));
});
