// 本番ビルドしたアプリを架空データで表示して確認する。外部への通信はすべて遮断する
import assert from 'node:assert/strict';
import { chromium, devices } from 'playwright';

const APP = 'http://app:3000';
const BASE = '/videos/00000000-0000-4000-8000-000000000001';
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkWF5fDwAC1wF4vIzq3QAAAABJRU5ErkJggg==', 'base64');
const fallbackOnly = process.argv.includes('--fallback');

const html = await (await fetch(APP + BASE)).text();
assert.ok(html.includes(`<link rel="canonical" href="https://www.seihekilab.com${BASE}"/>`), 'canonical');
assert.ok(html.includes('application/ld+json'), '構造化データ');
assert.equal((html.match(/<title>[^<]*<\/title>/)?.[0] ?? '').split('性癖ラボ').length - 1, 1, 'title のサイト名は 1 回');
assert.ok(html.includes('全編を見る'), 'CTA');
assert.match(html, /<meta name="description" content="[^"]*発売日: 2026\//, 'description は作品ごとの事実');
assert.match(html, /"@type":"ListItem","position":3/, 'パンくずの中間の階層');
if (fallbackOnly) {
  for (const p of ['related_series', 'related_performer', 'related_similar']) {
    assert.ok(!html.includes(`data-rec-placement="${p}"`), 'RPC がなければ関連作品を出さない');
  }
  // 女優×ジャンルは遅く、メーカーの表は読めない状態にしてある
  assert.ok(!html.includes('data-rec-placement="related_maker"'), '失敗した区分だけを省く');
  assert.ok(!html.includes('data-rec-placement="related_performer_tag"'), '遅い区分は打ち切る');
  const started = Date.now();
  const slow = await fetch(APP + BASE);
  await slow.text();
  assert.equal(slow.status, 200);
  assert.ok(Date.now() - started < 4000, '追加の区分を待ちすぎない');
  assert.ok(html.includes('data-rec-placement="related_genre"'), '遅いときはジャンルに切り替える');
  console.log('PASS | RPC が失敗しても作品ページは表示できる');
  process.exit(0);
}
for (const p of ['related_series', 'related_performer', 'related_similar']) {
  assert.ok(html.includes(`data-rec-placement="${p}"`), `SSR ${p}`);
}
const placements = [...html.matchAll(/<section aria-labelledby="(related_[a-z_]+)"/g)].map((m) => m[1]);
assert.deepEqual(placements, ['related_series', 'related_performer', 'related_performer_tag', 'related_maker', 'related_similar'], '区分の順');
const section = (p) => html.match(new RegExp(`<section aria-labelledby="${p}".*?</section>`, 's'))[0];
assert.ok(section('related_performer').includes('P1の出演作'), '出演者が 1 人なら名前の見出し');
assert.match(section('related_performer'), /href="\/performers\/[0-9a-f-]{36}"/, '女優ページへのもっと見る');
assert.match(section('related_performer_tag'), /href="\/performers\/[0-9a-f-]{36}\/tags\/[0-9a-f-]{36}"/, '女優×ジャンルへのもっと見る');
assert.ok(section('related_maker').includes('href="/makers/00000000-0000-4000-9000-000000000001"'), 'メーカーへのもっと見る');
assert.ok(!section('related_similar').includes('もっと見る'), '行き先がない区分には出さない');
assert.ok(!html.includes('メーカーのVR作品') && !section('related_maker').includes('メーカーの作品 52'), 'VR と配信終了は出さない');
const links = [...html.matchAll(/data-rec-position="\d+"[^>]*href="(\/videos\/[^"]+)"|href="(\/videos\/[^"]+)"[^>]*data-rec-position="/g)].map((m) => m[1] ?? m[2]);
assert.equal(links.length, 11, 'series 6、performer 1、performer_tag 1、maker 2、similar 1');
assert.equal(new Set(links).size, links.length, '同じ作品は 1 回だけ');
assert.ok(!section('related_maker').includes('00000000-0000-4000-8000-000000000055'), '同じ題名は出さない');

const plain = html.replaceAll('<!-- -->', '');
assert.ok(plain.includes('この作品について'), '紹介の見出し');
for (const fact of ['P1が出演する作品で、2026年1月2日に発売されました。', '収録時間は120分です。', 'ジャンルは「t1」', '当サイトにはP1の出演作が', 'この作品は発売日の古い順で1本目です']) {
  assert.ok(plain.includes(fact), fact);
}

const shared = await (await fetch(APP + '/videos/00000000-0000-4000-8000-000000000060')).text();
const about = shared.replaceAll('<!-- -->', '');
assert.ok(about.includes('当サイトにはQ1の出演作が2本あります。この作品は発売日の古い順で1本目です。'), '順番が決まるときは何本目かを出す');
assert.ok(about.includes('当サイトにはQ2の出演作が2本あります。'), '同じ日の作品があるときは本数だけ');
assert.ok(!about.includes('Q2の出演作が2本あります。この作品は'), '同じ日の作品があるときは順番を出さない');
const pick = (p) => shared.match(new RegExp(`<section aria-labelledby="${p}".*?</section>`, 's'))?.[0] ?? '';
assert.ok(pick('related_performer').includes('同じ出演者の作品'), '出演者が複数の見出し');
for (const name of ['Q1', 'Q2']) assert.ok(pick('related_performer').includes(`${name}の作品をもっと見る`), `${name} へのリンク`);
assert.match(pick('related_genre'), /href="\/tags\/[0-9a-f-]{36}"/, 'ジャンルへのもっと見る');
assert.equal((pick('related_genre').match(/data-rec-position="/g) ?? []).length, 6, 'ジャンルは 6 件まで');
console.log('PASS | SSR: 関連作品の内部リンク・canonical・構造化データ');

const gone = await (await fetch(APP + '/videos/00000000-0000-4000-8000-000000000099')).text();
assert.ok(gone.includes('この作品は配信終了しました'), '配信終了の案内');
assert.ok(/<meta name="robots" content="noindex, follow"/.test(gone), 'noindex');
assert.ok(!gone.includes('全編を見る') && !gone.includes('al.fanza.co.jp'), '購入導線を出さない');
console.log('PASS | 配信終了の作品ページ');

const browser = await chromium.launch();
for (const [name, options] of [['desktop', { viewport: { width: 1280, height: 900 } }], ['mobile', devices['iPhone 13']]]) {
  const context = await browser.newContext(options);
  await context.route('**/*', (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === '/_next/image' || url.hostname.endsWith('.dmm.co.jp')) return route.fulfill({ contentType: 'image/png', body: PNG });
    if (url.hostname !== 'app') return route.abort();
    return route.continue();
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(APP + BASE);
  const events = async (n) => (await page.evaluate(() => (window.dataLayer ?? []).map((a) => Array.from(a)))).filter((a) => a[0] === 'event' && a[1] === n).map((a) => a[2]);

  const cta = await page.getByText('全編を見る').boundingBox();
  const heading = await page.getByRole('heading', { name: '同じシリーズの作品' }).boundingBox();
  assert.ok(cta.y < heading.y, 'CTA は関連作品より上');
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), '横スクロールが出ない');
  const srcs = await page.locator('img[src*="dmm.co.jp"]').evaluateAll((list) => list.map((img) => img.getAttribute('src')));
  assert.ok(srcs.length > 0 && srcs.every((src) => src.startsWith('https://pics.dmm.co.jp/')), 'FANZA の画像は変換せず直接表示する');
  await page.screenshot({ path: `/out/${name}.png`, fullPage: true });

  const all = ['related_series', 'related_performer', 'related_performer_tag', 'related_maker', 'related_similar'];
  for (const p of all) {
    await page.locator(`[data-rec-placement="${p}"]`).scrollIntoViewIfNeeded();
    await page.waitForTimeout(400);
  }
  const views = await events('recommendation_view');
  assert.deepEqual(views.map((v) => v.placement_id).sort(), [...all].sort());
  assert.equal(views[0].algorithm, 'rule_v2');

  // もっと見るは導線として数え、推薦枠のクリックには含めない
  await page.locator('[data-nav-placement="related_maker_all"]').evaluate((a) => {
    a.addEventListener('click', (e) => e.preventDefault(), { once: true });
  });
  await page.locator('[data-nav-placement="related_maker_all"]').click();
  assert.equal((await events('recommendation_click')).length, 0);
  assert.deepEqual((await events('select_item')).map((e) => [e.placement_id, e.item_type]), [['related_maker_all', 'maker']]);
  await page.evaluate(() => { window.dataLayer.length = 0; });

  await page.locator('[data-rec-placement="related_similar"] a').first().click();
  await page.waitForURL('**/videos/00000000-0000-4000-8000-000000000030');
  await page.getByRole('heading', { level: 1, name: '内容が近い作品' }).waitFor();
  const clicks = await events('recommendation_click');
  assert.equal(clicks.length, 1);
  assert.deepEqual(
    [clicks[0].placement_id, clicks[0].position, clicks[0].destination_type, clicks[0].page_type],
    ['related_similar', 1, 'video', 'video'],
  );
  const selects = await events('select_item');
  assert.equal(selects.length, 1, 'select_item は 1 回だけ');
  assert.equal(selects[0].placement_id, 'related_similar');
  const sent = JSON.stringify([...views, ...clicks, ...selects]);
  assert.ok(!/00000000-0000|内容が近い|P1|t1/.test(sent), '作品ID・題名・出演者・タグを送らない');
  assert.deepEqual(errors, []);
  console.log(`PASS | ${name}: 表示順・横幅・計測・次の作品への遷移`);
  await context.close();
}
await browser.close();
