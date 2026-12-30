// 取り込みの変換と書き込みを、実際の PostgREST を通して確認する(入力はすべて合成データ)。
import { test, before } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { createCatalogWriter, writeVideo, replaceRankings } from '../catalog-write.ts';
import { mapFanzaItem } from '../fanza-item.ts';
import { parseMgsDetail } from '../mgs-detail.ts';

const require = createRequire('/opt/test/package.json');
const { PostgrestClient } = require('@supabase/postgrest-js');
const cheerio = require('cheerio');
const db = new PostgrestClient(process.env.POSTGREST_URL);
const url = (p) => `https://example.invalid/${p}`;

const item = (id, over = {}) => ({
  content_id: id, title: 'title', date: '2026-01-02 10:00:00', volume: '120', maker_product: `code-${id}`,
  URL: url('item'), affiliateURL: url('aff'), prices: { price: '500~' },
  imageURL: { large: url('large.jpg'), list: url('list.jpg'), small: url('small.jpg') },
  sampleImageURL: { sample_l: { image: [url('s1.jpg')] } },
  sampleMovieURL: { size_720_480: url('p.mp4') },
  iteminfo: { genre: [{ name: 'g1' }, { name: 'g2' }], actress: [{ id: 11, name: 'p1' }], maker: [{ name: 'm' }] },
  ...over,
});
// 応答がほとんど欠けた状態
const bare = (id) => ({ content_id: id, title: 'title' });

async function snapshot(externalId) {
  const video = await db.from('videos').select('*').eq('external_id', externalId).single();
  assert.equal(video.error, null);
  const list = async (table, column) => (await db.from(table).select(column).eq('video_id', video.data.id))
    .data.map((r) => r[column]).sort();
  return { video: video.data, tags: await list('video_tags', 'tag_id'), performers: await list('video_performers', 'performer_id') };
}
const write = async (raw, source = 'FANZA', writer = createCatalogWriter(db)) =>
  assert.equal(await writeVideo(writer, mapFanzaItem(raw, source)), true);
const count = async (table) => (await db.from(table).select('*', { count: 'exact', head: true })).count;

before(async () => {
  for (let i = 0; ; i++) {
    const { error } = await db.from('videos').select('id').limit(1);
    if (!error) return;
    if (i === 60) throw new Error('PostgREST did not become ready');
    await new Promise((r) => setTimeout(r, 500));
  }
});

test('new work is inserted with its relations, and a rerun changes nothing', async () => {
  await write(item('new'));
  const first = await snapshot('new');
  assert.equal(first.tags.length, 2);
  assert.equal(first.performers.length, 1);
  assert.equal(first.video.has_performer, true);
  assert.equal(first.video.duration_seconds, 7200);
  const totals = [await count('videos'), await count('tags'), await count('performers'), await count('video_tags')];
  await write(item('new'));
  assert.deepEqual(await snapshot('new'), first);
  assert.deepEqual([await count('videos'), await count('tags'), await count('performers'), await count('video_tags')], totals);
});

test('changed values are applied; new relations are added without removing old ones', async () => {
  await write(item('update'));
  const first = await snapshot('update');
  await write(item('update', { title: 'renamed', prices: { price: '700' }, iteminfo: { genre: [{ name: 'g3' }] } }));
  const second = await snapshot('update');
  assert.equal(second.video.title, 'renamed');
  assert.equal(second.video.price, 700);
  assert.equal(second.tags.length, 3);
  assert.deepEqual(second.performers, first.performers);
});

test('an incomplete response keeps attributes and relations', async () => {
  await write(item('sparse'));
  const first = await snapshot('sparse');
  await write({ ...bare('sparse'), volume: '0', date: 'unknown', prices: { price: '' }, imageURL: {}, iteminfo: {} });
  assert.deepEqual(await snapshot('sparse'), first);
});

test('substitute and guessed image URLs never replace real ones, but fill empty columns', async () => {
  await write(item('img'), 'FANZA_AMATEUR');
  const first = await snapshot('img');
  await write(item('img', { imageURL: { list: url('list.jpg') }, sampleImageURL: undefined }), 'FANZA_AMATEUR');
  assert.deepEqual(await snapshot('img'), first);

  await write(item('img2', { imageURL: { list: url('xjm.jpg') }, sampleImageURL: undefined }), 'FANZA_AMATEUR');
  const filled = (await snapshot('img2')).video;
  assert.equal(filled.thumbnail_url, url('xjm.jpg'));
  assert.equal(filled.image_urls.length, 5);
  await write(item('img2'), 'FANZA_AMATEUR');
  const real = (await snapshot('img2')).video;
  assert.equal(real.thumbnail_url, url('large.jpg'));
  assert.deepEqual(real.image_urls, [url('s1.jpg')]);
});

test('responses without an id or title are rejected and write nothing', async () => {
  const before = await count('videos');
  assert.equal(mapFanzaItem({ title: 't' }, 'FANZA'), null);
  assert.equal(mapFanzaItem({ content_id: 'x', title: '  ' }, 'FANZA'), null);
  assert.equal(await writeVideo(createCatalogWriter(db), { values: { external_id: '', title: 't', source: 'FANZA' }, genres: [], performers: [] }), false);
  assert.equal(await count('videos'), before);
});

test('a performer without a name is not created under its ID', async () => {
  const before = await count('performers');
  await write(item('noname', { iteminfo: { actress: [{ id: 999 }] } }));
  assert.equal(await count('performers'), before);
  assert.deepEqual((await snapshot('noname')).performers, []);
});

test('a manually corrected performer name and tag group survive ingestion', async () => {
  await write(item('manual', { iteminfo: { genre: [{ name: 'gm' }], actress: [{ id: 22, name: 'before' }] } }));
  const group = (await db.from('tag_groups').insert({ name: 'manual-group' }).select('id').single()).data.id;
  await db.from('tags').update({ tag_group_id: group }).eq('name', 'gm');
  await db.from('performers').update({ name: 'corrected' }).eq('fanza_actress_id', '22');
  await db.from('tag_groups').insert({ name: '未分類' });
  await write(item('manual', { iteminfo: { genre: [{ name: 'gm' }], actress: [{ id: 22, name: 'before' }] } }),
    'FANZA', createCatalogWriter(db, new Map([['gm', '未分類']])));
  assert.equal((await db.from('performers').select('name').eq('fanza_actress_id', '22').single()).data.name, 'corrected');
  assert.equal((await db.from('tags').select('tag_group_id').eq('name', 'gm').single()).data.tag_group_id, group);
});

test('concurrent imports of the same work converge to one row without losing values', async () => {
  const complete = item('race', { iteminfo: { genre: [{ name: 'gr' }], actress: [{ id: 33, name: 'pr' }] } });
  const sparse = { ...bare('race'), maker_product: 'code-race', iteminfo: { actress: [{ id: 33, name: 'other' }] } };
  await Promise.all([write(complete), write(sparse), write(complete), write(sparse)]);
  const result = await snapshot('race');
  assert.equal(result.video.price, 500);
  assert.equal(result.video.thumbnail_url, url('large.jpg'));
  assert.equal(result.tags.length, 1);
  assert.equal(result.performers.length, 1);
});

const page = (body) => cheerio.load(`<html><head><title>error | MGS動画</title></head><body>${body}</body></html>`);

test('MGS pages that cannot be parsed return nothing', () => {
  for (const body of ['', '<h1 class="tag">エラー</h1>', '<div class="detail_data"><table><tr><th>品番：</th><td>X-1</td></tr></table></div>']) {
    assert.equal(parseMgsDetail(page(body), 'X-1'), null, body);
  }
});

test('MGS price is the lowest current price, and images are the linked full-size captures', () => {
  const option = (details) => `<label class="price-option"><div class="price-option-details">${details}</div></label>`;
  const shot = (i) => `<li><a class="sample_image" href="https://image.mgstage.com/cap_e_${i}.jpg"><img src="https://image.mgstage.com/cap_t1_${i}.jpg"></a></li>`;
  const parsed = parseMgsDetail(page('<h1 class="tag">t</h1><div class="detail_data"><table><tr><th>品番：</th><td>X-1</td></tr></table></div>'
    + option('<span class="pre-sale-price">1,630円</span><span class="now-price">1,141<span class="price-suffix">円(税込)</span></span>')
    + option('<span class="now-price">546<span class="price-suffix">円(税込)</span></span>')
    + `<ul>${shot(0)}${shot(1)}</ul>`), 'X-1');
  assert.equal(parsed.values.price, 546);
  assert.deepEqual(parsed.values.image_urls, ['https://image.mgstage.com/cap_e_0.jpg', 'https://image.mgstage.com/cap_e_1.jpg']);
});

test('MGS missing fields stay empty, and points are not read as a price', () => {
  const parsed = parseMgsDetail(page('<h1 class="tag">t</h1><div class="detail_data"><table><tr><th>品番：</th><td>X-1</td></tr><tr><th>ポイント：</th><td>100</td></tr><tr><th>収録時間：</th><td>0min</td></tr></table></div>'), 'X-1');
  assert.equal(parsed.values.external_id, 'mgs_X-1');
  for (const k of ['price', 'duration_seconds', 'product_released_at', 'thumbnail_url', 'image_urls', 'affiliate_url']) {
    assert.equal(parsed.values[k], null, k);
  }
});

test('ranking replacement overwrites by rank and drops only the ranks that fell out', async () => {
  const rows = (ids, source = 'r') => ids.map((external_id, i) => ({ source, rank: i + 1, external_id, video_id: null }));
  const read = async (source = 'r') => (await db.from('fanza_rankings').select('external_id').eq('source', source).order('rank')).data.map((r) => r.external_id);
  assert.equal((await replaceRankings(db, 'r', rows(['a', 'b', 'c']))).error, null);
  await replaceRankings(db, 'other', rows(['z'], 'other'));
  assert.equal((await replaceRankings(db, 'r', rows(['b', 'd']))).error, null);
  assert.deepEqual(await read(), ['b', 'd']);
  assert.ok((await replaceRankings(db, 'r', [])).error);
  assert.ok((await replaceRankings(db, 'r', [{ source: 'r', rank: 1, external_id: null }])).error);
  assert.deepEqual(await read(), ['b', 'd']);
  assert.deepEqual(await read('other'), ['z']);
});
