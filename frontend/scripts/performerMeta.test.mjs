import assert from 'node:assert/strict';
import test from 'node:test';
import { performerMeta, performerNames } from '../src/lib/performerMeta.ts';
import { isIndexable, profileVideoCount } from '../src/lib/indexing.mjs';

const base = { name: 'テスト女優', siteName: '性癖ラボ', page: 1, total: 1234 };

test('作品数・配信時期・主なジャンルを title と description に入れる', () => {
  const { title, description } = performerMeta({
    ...base,
    firstReleasedAt: '2019-05-01T00:00:00+09:00',
    latestReleasedAt: '2026-12-01T00:00:00+09:00',
    genres: ['巨乳', '人妻', '中出し', '素人'],
  });
  assert.equal(title, 'テスト女優 の出演AV動画一覧（全1,234作品・2019〜2026年・巨乳・人妻） | 性癖ラボ');
  assert.equal(description, 'テスト女優の出演アダルト動画一覧。全1,234作品を掲載。配信時期は2019年5月〜2026年12月。主なジャンルは巨乳・人妻・中出し。性癖ラボでテスト女優の作品をまとめてチェックできます。');
});

test('無い項目は省く', () => {
  const { title, description } = performerMeta({ ...base, total: 2 });
  assert.equal(title, 'テスト女優 の出演AV動画一覧 | 性癖ラボ');
  assert.equal(description, 'テスト女優の出演アダルト動画一覧。全2作品を掲載。性癖ラボでテスト女優の作品をまとめてチェックできます。');
  assert.equal(performerMeta({ ...base, total: 9 }).title, 'テスト女優 の出演AV動画一覧 | 性癖ラボ');
  assert.equal(performerMeta({ ...base, total: 10 }).title, 'テスト女優 の出演AV動画一覧（全10作品） | 性癖ラボ');
  assert.equal(performerMeta({ ...base, total: 0 }).title, 'テスト女優 の出演AV動画一覧 | 性癖ラボ');
});

test('同じ年月は 1 つにまとめ、日本時間で数える。2 ページ目は番号を残す', () => {
  // UTC では 2023-12-31 だが、日本時間では 2024-01-01
  const at = '2023-12-31T15:00:00Z';
  const { title, description } = performerMeta({ ...base, page: 2, total: 30, firstReleasedAt: at, latestReleasedAt: at });
  assert.equal(title, 'テスト女優 の出演AV動画一覧（2ページ目）（全30作品・2024年） | 性癖ラボ');
  assert.match(description, /配信時期は2024年1月。/);
});

test('括弧書きの名前は別名に分ける', () => {
  assert.deepEqual(performerNames('新名（旧名、別名）', 'しんめい（きゅうめい、べつめい）'), { main: '新名', aliases: ['旧名', '別名'], reading: 'しんめい' });
  assert.deepEqual(performerNames('テスト(てすと)'), { main: 'テスト', aliases: ['てすと'], reading: null });
});

test('読みは分けられないときと無いときに出さない', () => {
  assert.equal(performerNames('新名（旧名）', 'しんめいきゅうめい').reading, null);
  assert.equal(performerNames('テスト女優', 'てすとじょゆう').reading, 'てすとじょゆう');
  assert.equal(performerNames('テスト女優', null).reading, null);
});

test('公開リストとプロフィールは 3 作品から索引させる', () => {
  assert.equal(isIndexable(2), false);
  assert.equal(isIndexable(3), true);
  assert.equal(profileVideoCount([{ video_count: 1 }, { video_count: 2 }, { video_count: null }]), 3);
});
