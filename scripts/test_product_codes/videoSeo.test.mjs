import test from 'node:test';
import assert from 'node:assert/strict';
import { breadcrumbParent, titleWithContext, videoDescription } from '../../frontend/src/lib/videoSeo.ts';

test('短い作品名にだけ出演者かメーカーを足す', () => {
  assert.equal(titleWithContext('うに', ['架空花子'], '架空社'), 'うに（架空花子）');
  assert.equal(titleWithContext('うに', ['あ子', 'い子', 'う子'], null), 'うに（あ子・い子）');
  assert.equal(titleWithContext('うに', [], '架空社'), 'うに（架空社）');
  assert.equal(titleWithContext('うに', [], '----'), 'うに');
  assert.equal(titleWithContext('架空花子', ['架空花子'], null), '架空花子');
  const long = 'これは十分に長い架空の作品名です';
  assert.equal(titleWithContext(long, ['架空花子'], '架空社'), long);
  assert.equal(titleWithContext('あ'.repeat(14), ['架空花子'], null), `${'あ'.repeat(14)}（架空花子）`);
  assert.equal(titleWithContext('あ'.repeat(15), ['架空花子'], null), 'あ'.repeat(15));
  assert.equal(titleWithContext('架空花子の一日', ['架空花子', '架空桃子'], null), '架空花子の一日（架空桃子）');
});

const base = { title: '架空の作品', code: null, performers: [], maker: null, releasedAt: null, durationSeconds: null };

test('description は事実を先に置き、欠けた項目は省く', () => {
  assert.equal(videoDescription(base), '架空の作品');
  assert.equal(
    videoDescription({ ...base, code: 'ABC-001', performers: ['架空花子'], maker: '架空社', releasedAt: '2026-01-01T00:00:00+09:00', durationSeconds: 7200 }),
    '品番: ABC-001。出演: 架空花子。メーカー: 架空社。発売日: 2026/1/1。収録時間: 120分。架空の作品',
  );
  assert.equal(videoDescription({ ...base, performers: ['a', 'b', 'c', 'd', 'e'], maker: '----' }), '出演: a、b、c ほか2人。架空の作品');
  assert.equal(videoDescription({ ...base, title: 'あ'.repeat(200) }).length, 120);
});

test('パンくずは出演者が 1 人ならその人、そうでなければメーカー', () => {
  const maker = { name: '架空社', href: '/makers/m1' };
  assert.deepEqual(breadcrumbParent([{ id: 'p1', name: '架空花子' }], maker), { name: '架空花子', href: '/performers/p1' });
  assert.deepEqual(breadcrumbParent([{ id: 'p1', name: 'a' }, { id: 'p2', name: 'b' }], maker), maker);
  assert.equal(breadcrumbParent([], undefined), null);
});
