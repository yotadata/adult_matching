import test from 'node:test';
import assert from 'node:assert/strict';
import { breadcrumbParent, searchablePreview, titleWithContext, videoDescription, videoObjectJsonLd, withVideoLead } from '../../frontend/src/lib/videoSeo.ts';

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

test('動画がある作品は、出演者名の書き出しで伝える', () => {
  assert.equal(
    videoDescription({ ...base, hasVideo: true, performers: ['架空花子'], maker: '架空社' }),
    '架空花子の出演作を動画でチェック。メーカー: 架空社。架空の作品',
  );
  assert.equal(videoDescription({ ...base, hasVideo: true, performers: ['a', 'b', 'c', 'd', 'e'] }), 'a、b、c ほか2人の出演作を動画でチェック。架空の作品');
  assert.equal(videoDescription({ ...base, hasVideo: true }), '動画でチェック。架空の作品');
  assert.equal(videoDescription({ ...base, hasVideo: false }), '架空の作品');
  assert.equal(withVideoLead('あ'.repeat(200), ['架空花子']).length, 120);
});

test('動画の構造化データは、必須項目がそろうときだけ出す', () => {
  const video = {
    title: '架空の作品', description: null, source: 'FANZA', thumbnailUrl: 'https://example.com/t.jpg',
    releasedAt: '2026-01-01T00:00:00+09:00', preview: { type: 'iframe', url: 'https://example.com/embed' },
  };
  const now = new Date('2026-06-01T00:00:00Z');
  const json = videoObjectJsonLd(video, now);
  assert.equal(json.embedUrl, 'https://example.com/embed');
  assert.equal(json.uploadDate, '2025-12-31T15:00:00.000Z');
  assert.equal(json.description, '架空の作品');
  assert.equal('duration' in json, false);
  assert.equal(videoObjectJsonLd({ ...video, preview: { type: 'mp4', url: 'https://example.com/v.mp4' } }, now).contentUrl, 'https://example.com/v.mp4');
  for (const missing of [{ preview: null }, { source: 'FANZA_AMATEUR' }, { thumbnailUrl: null }, { releasedAt: null }, { releasedAt: '2027-01-01T00:00:00Z' }]) {
    assert.equal(videoObjectJsonLd({ ...video, ...missing }, now), null);
  }
});

test('配信終了と VR の作品は、動画があると扱わない', () => {
  assert.equal(searchablePreview('p', false, false), 'p');
  assert.equal(searchablePreview('p', true, false), null);
  assert.equal(searchablePreview('p', false, true), null);
});
