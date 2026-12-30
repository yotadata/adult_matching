import assert from 'node:assert/strict';
import test from 'node:test';
import { summarizeDryRun } from './dryRun.ts';

test('項目ごとの取得件数だけを数え、中身は出さない', () => {
  const full = { values: { title: '題名', price: 500, series: null }, genres: ['a'], performers: [] };
  const empty = { values: { title: '', price: null }, genres: [], performers: ['名前'] };
  const summary = summarizeDryRun([full, empty, null]);
  assert.equal(summary.checked, 3);
  assert.equal(summary.parsed, 2);
  assert.equal(summary.failed, 1);
  assert.equal(summary.filled.title, 1);
  assert.equal(summary.filled.price, 1);
  assert.equal(summary.filled.series, 0);
  assert.equal(summary.filled.genres, 1);
  assert.equal(summary.filled.performers, 1);
  assert.ok(!JSON.stringify(summary).includes('題名'));
});
