import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const APP = 'http://app:3000';
const SITE = 'https://www.seihekilab.com';
const TAG = '/tags/10000000-0000-4000-8000-000000000001';
const SMALL = '/tags/10000000-0000-4000-8000-000000000002';
const EMPTY = '/tags/10000000-0000-4000-8000-000000000003';
const PERFORMER = '/performers/20000000-0000-4000-8000-000000000001';
const NO_WORKS = '/performers/20000000-0000-4000-8000-000000000002';
const MERGED = '/performers/20000000-0000-4000-8000-000000000003';
const num = (s) => Number(s.replace('作品 ', ''));
const range = (from, to) => Array.from({ length: from - to + 1 }, (_, i) => from - i);

const browser = await chromium.launch();
// JavaScript を切り、SSR の HTML だけで確認する
const page = await (await browser.newContext({ javaScriptEnabled: false, viewport: { width: 1280, height: 900 } })).newPage();

async function open(path) {
  const res = await page.goto(APP + path);
  const titles = (await page.locator('a[href^="/videos/"] p:first-of-type').allTextContents()).map(num);
  return { status: res.status(), titles };
}
const canonical = () => page.locator('link[rel="canonical"]').getAttribute('href');
const jsonLd = async () => JSON.parse(await page.locator('script[type="application/ld+json"]').textContent());

for (const [base, total] of [[TAG, 60], [PERFORMER, 30]]) {
  const first = await open(base);
  assert.equal(first.status, 200);
  assert.deepEqual(first.titles, range(total, total - 23), `${base} 1 ページ目は新しい順`);
  assert.equal(await canonical(), SITE + base);
  assert.match(await page.textContent('body'), new RegExp(`全 ${total} 作品`));
  assert.equal(await page.locator('a[rel="prev"]').count(), 0);

  await page.click('a[rel="next"]');
  assert.equal(page.url(), `${APP}${base}?page=2`);
  assert.equal(await canonical(), `${SITE}${base}?page=2`);
  assert.match(await page.title(), /2ページ目/);
  const ld = await jsonLd();
  assert.equal(ld[0].url, `${SITE}${base}?page=2`);
  assert.equal(ld[0].mainEntity.itemListElement[0].position, 25);
  assert.equal(ld[1]['@type'], 'BreadcrumbList');
  assert.equal(await page.locator('a[rel="prev"]').getAttribute('href'), base);

  const last = Math.ceil(total / 24);
  const tail = await open(`${base}?page=${last}`);
  assert.deepEqual(tail.titles, range(total - (last - 1) * 24, 1), `${base} 最終ページ`);
  assert.equal(await page.locator('a[rel="next"]').count(), 0);

  for (const bad of [`?page=${last + 1}`, '?page=0', '?page=abc', '?page=999999']) {
    assert.equal((await open(base + bad)).status, 404, base + bad);
  }
  const one = await page.request.get(`${APP}${base}?page=1`, { maxRedirects: 0 });
  assert.equal(one.status(), 308);
  assert.equal(one.headers().location, base);
}

const small = await open(SMALL);
assert.deepEqual(small.titles, [3, 2, 1]);
assert.equal(await page.locator('nav[aria-label="ページ送り"]').count(), 0);
// 作品が無いジャンルと存在しない ID は 404
for (const missing of [EMPTY, '/tags/10000000-0000-4000-8000-00000000ffff', '/performers/20000000-0000-4000-8000-00000000ffff', '/tags/not-a-uuid', '/performers/not-a-uuid']) {
  assert.equal((await open(missing)).status, 404, missing);
}

// 作品が無い出演者は 200 だが索引させない
assert.equal((await open(NO_WORKS)).status, 200);
assert.match(await page.textContent('body'), /現在、掲載している作品はありません/);
assert.match(await page.locator('meta[name="robots"]').getAttribute('content'), /noindex/);
await open(PERFORMER);
assert.equal(await page.locator('meta[name="robots"][content*="noindex"]').count(), 0);

// 統合した人の旧 URL は統合先へ 308
for (const path of [MERGED, `${MERGED}?page=2`]) {
  const res = await page.request.get(APP + path, { maxRedirects: 0 });
  assert.equal(res.status(), 308, path);
  assert.equal(res.headers().location, PERFORMER);
}

// 紹介の文: 作品が少ない女優は 1 本ごとの情報も出す
const body = async (path) => { await open(path); return page.textContent('body'); };
const few = await body('/performers/20000000-0000-4000-8000-000000000004');
assert.match(few, /当サイトに収録している少数の女優の出演作は2本です。/);
assert.match(few, /2025年4月発売、収録60分、メーカー: テストメーカー/);
assert.doesNotMatch(await body(PERFORMER), /収録60分/);
// ジャンルは 1 ページ目にだけ、出演作が多い女優を出す
assert.match(await body(TAG), /このジャンルの出演作が多い女優は、テスト女優（30本）などです。/);
assert.equal(await page.locator(`a[href="${PERFORMER}/tags/10000000-0000-4000-8000-000000000001"]`).count(), 1);
assert.doesNotMatch(await body(`${TAG}?page=2`), /このジャンルの出演作が多い女優/);

// ジャンル一覧とサイトマップ用の問い合わせは、作品があるジャンルだけ
await open('/tags');
assert.equal(await page.locator(`a[href="${EMPTY}"]`).count(), 0);
assert.equal(await page.locator(`a[href="${SMALL}"]`).count(), 1);
const listed = await (await page.request.get('http://proxy:8000/rest/v1/tags?select=id,tag_video_totals!inner(video_count)&tag_video_totals.video_count=gt.0&order=id')).json();
assert.deepEqual(listed.map((t) => '/tags/' + t.id), [TAG, SMALL]);

await open(`${TAG}?page=2`);
await page.screenshot({ path: '/out/tag-desktop.png', fullPage: true });
await page.setViewportSize({ width: 390, height: 844 });
await open(PERFORMER);
await page.screenshot({ path: '/out/performer-mobile.png', fullPage: true });
await browser.close();
console.log('e2e ok');
