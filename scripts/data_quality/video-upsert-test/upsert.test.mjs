// 実際の PostgREST と postgrest-js を通して、取り込みと同じ upsertVideo を確認する。
import { test, before } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { upsertVideo } from '../video-upsert.ts';
import backfill from '../../fanza_backfill_metadata/update-video.js';

const { PostgrestClient } = createRequire('/opt/test/package.json')('@supabase/postgrest-js');
const db = new PostgrestClient(process.env.POSTGREST_URL);

const filled = {
  title: 'title', description: 'description', thumbnail_url: 'https://example.invalid/t.jpg',
  thumbnail_vertical_url: 'https://example.invalid/v.jpg', preview_video_url: 'https://example.invalid/p.mp4',
  sample_video_url: 'https://example.invalid/s.mp4', product_released_at: '2026-01-02T00:00:00+00:00',
  duration_seconds: 3600, director: 'director', series: 'series', maker: 'maker', label: 'label',
  product_url: 'https://example.invalid/item', affiliate_url: 'https://example.invalid/aff', price: 500,
  image_urls: ['https://example.invalid/1.jpg'], distribution_code: 'dist', maker_code: 'code', source: 'test',
};
const nullable = Object.keys(filled).filter((k) => k !== 'title' && k !== 'source');
const all = (value) => Object.fromEntries(nullable.map((k) => [k, value]));

async function row(externalId) {
  const { data, error } = await db.from('videos').select('*').eq('external_id', externalId).single();
  assert.equal(error, null);
  return data;
}
async function write(payload) {
  const { data, error } = await upsertVideo(db, payload);
  assert.equal(error, null);
  return data.id;
}

before(async () => {
  for (let i = 0; ; i++) {
    const { error } = await db.from('videos').select('id').limit(1);
    if (!error) return;
    if (i === 60) throw new Error('PostgREST did not become ready');
    await new Promise((r) => setTimeout(r, 500));
  }
});

test('empty values keep every existing column', async () => {
  for (const [name, empty] of Object.entries({ null: null, undefined: undefined, blank: '', array: [] })) {
    const external_id = `keep-${name}`;
    const id = await write({ ...filled, external_id, maker_code: external_id });
    const beforeRow = await row(external_id);
    assert.equal(await write({ external_id, title: 'title', source: 'test', ...all(empty) }), id);
    assert.deepEqual(await row(external_id), beforeRow, name);
  }
});

test('values overwrite, and only the empty columns are preserved', async () => {
  const external_id = 'mixed';
  await write({ ...filled, external_id, maker_code: external_id });
  const beforeRow = await row(external_id);
  const changed = { title: 'new title', price: 0, maker: 'new maker', image_urls: ['https://example.invalid/2.jpg'] };
  await write({ external_id, source: 'test', ...all(null), ...changed });
  assert.deepEqual(await row(external_id), { ...beforeRow, ...changed });
});

test('values fill columns that were empty', async () => {
  const external_id = 'fill';
  await write({ external_id, title: 'title', source: 'test', ...all(null) });
  await write({ ...filled, external_id, maker_code: external_id });
  assert.equal((await row(external_id)).affiliate_url, filled.affiliate_url);
});

test('new rows are inserted, with column defaults applied', async () => {
  await write({ external_id: 'new-sparse', title: 'title', source: 'test', ...all(null) });
  const sparse = await row('new-sparse');
  for (const k of nullable.filter((k) => k !== 'external_id')) assert.equal(sparse[k], null, k);
  assert.equal(sparse.has_performer, false);
  assert.ok(sparse.published_at && sparse.created_at);

  await write({ ...filled, external_id: 'new-full', maker_code: 'new-full' });
  const full = await row('new-full');
  for (const [k, v] of Object.entries(filled)) if (k !== 'maker_code') assert.deepEqual(full[k], v, k);
});

test('empty required columns fail without touching the existing row', async () => {
  const external_id = 'required';
  await write({ ...filled, external_id, maker_code: external_id });
  const beforeRow = await row(external_id);
  const { error } = await upsertVideo(db, { external_id, title: '', source: 'test', price: 1 });
  assert.equal(error?.code, '23502');
  assert.deepEqual(await row(external_id), beforeRow);
});

test('backfill update keeps columns whose fetched value is empty', async () => {
  const external_id = 'backfill';
  await write({ ...filled, external_id, maker_code: external_id });
  const beforeRow = await row(external_id);
  const empty = { thumbnail_url: null, thumbnail_vertical_url: '', product_url: undefined, affiliate_url: null, product_released_at: null };
  await backfill.updateVideo(db, { external_id, ...empty });
  assert.deepEqual(await row(external_id), beforeRow);
  const affiliate_url = 'https://example.invalid/new-aff';
  await backfill.updateVideo(db, { external_id, ...empty, affiliate_url });
  assert.deepEqual(await row(external_id), { ...beforeRow, affiliate_url });
});

// 対照: 除かずに送ると NULL で上書きされる。このテストが前提の確認になる。
test('control: sending null directly does overwrite', async () => {
  const external_id = 'control';
  await write({ ...filled, external_id, maker_code: external_id });
  const { error } = await db.from('videos')
    .upsert([{ external_id, title: 'title', source: 'test', maker: null, label: undefined }], { onConflict: 'external_id' });
  assert.equal(error, null);
  const after = await row(external_id);
  assert.equal(after.maker, null);
  assert.equal(after.label, null);
});
