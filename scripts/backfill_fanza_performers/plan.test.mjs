import test from 'node:test';
import assert from 'node:assert/strict';
import { buildPlan } from './plan.ts';

const video = (id, { sample = 'https://example.test/s', title = 't', performers = [{ id: 1 }], genres = ['g'] } = {}) => ({
  values: { external_id: id, title, sample_video_url: sample, product_released_at: '2010-01-01T00:00:00' },
  genres,
  performers,
});
const none = { videoIds: new Set(), fanzaActressIds: new Set(['1']), tagNames: new Set(['g']) };

test('重複と取り込み済みと VR を除いて数える', () => {
  const { summary } = buildPlan(['1', '2'], [
    video('a'), video('a'), video('b', { sample: null, performers: [{ id: 1 }, { id: 3 }] }),
    video('c', { title: '【VR】x' }), video('d', { performers: [{ id: 2 }] }),
  ], { ...none, videoIds: new Set(['d']) });
  assert.equal(summary.apiVideos, 4);
  assert.equal(summary.alreadyInDb, 1);
  assert.equal(summary.excludedVr, 1);
  assert.equal(summary.all.toInsert, 2);
  assert.equal(summary.all.withSample, 1);
  assert.equal(summary.all.targetsRestored, 1);
  assert.equal(summary.all.newPerformers, 1);
});

test('総集編を除いた数を別に出す', () => {
  const cast = Array.from({ length: 11 }, (_, i) => ({ id: i + 1 }));
  const { summary } = buildPlan(['1'], [video('a', { performers: cast })], none);
  assert.equal(summary.all.toInsert, 1);
  assert.equal(summary.all.newPerformers, 10);
  assert.equal(summary.withoutCompilations.toInsert, 0);
  assert.equal(summary.withoutCompilations.targetsRestored, 0);
});

test('ジャンルだけで分かる VR も除く', () => {
  const { summary } = buildPlan(['1'], [video('a', { genres: ['VR専用'] }), video('b', { genres: ['ハイクオリティVR'] })], none);
  assert.equal(summary.excludedVr, 2);
  assert.equal(summary.all.toInsert, 0);
});

test('総集編の境界は 10 人まで残す', () => {
  const cast = (n) => Array.from({ length: n }, (_, i) => ({ id: i + 1 }));
  const { summary } = buildPlan(['1'], [video('a', { performers: cast(10) }), video('b', { performers: cast(11) })], none);
  assert.equal(summary.withoutCompilations.toInsert, 1);
});

test('紐付けの数と新しいジャンルを数える', () => {
  const { summary } = buildPlan(['1'], [
    video('a', { performers: [{ id: 1 }, { id: 1 }, { id: 2 }], genres: ['g', 'h', 'h'] }),
  ], none);
  assert.equal(summary.all.videoPerformerLinks, 2);
  assert.equal(summary.all.videoTagLinks, 2);
  assert.deepEqual(summary.all.newTags, ['h']);
});
