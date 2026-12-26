import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const APP = 'http://app:3000';
const browser = await chromium.launch();
const page = await (await browser.newContext({ javaScriptEnabled: false, viewport: { width: 1280, height: 900 } })).newPage();
const names = () => page.locator('a[href^="/performers/"] [data-performer-name]').allTextContents();
const open = async (path) => { assert.equal((await page.goto(APP + path)).status(), 200, path); return names(); };

const all = await open('/performers');
assert.deepEqual(all.slice(0, 2), ['あいだ ひなの', '青木楓'], '五十音順');
assert.match(await page.textContent('body'), /全 165 人/);
const tail = await open('/performers?page=3');
assert.deepEqual(tail.slice(-3), ['七瀬未詳', 'NOA', '＠ななし'], '読み不明は末尾、記号は最後');

const row = (r) => open(`/performers?row=${r}`);
assert.ok((await row('ア')).includes('青木美咲'));
assert.ok((await row('カ')).includes('ガーネット莉子'), '濁点は清音の行');
assert.ok((await row('マ')).includes('@MIO'), '記号付きでも読みの行');
assert.ok((await row('ハ')).includes('ひめの蘭'), '読みが無いかな名は名前で分ける');
assert.equal((await row('サ')).length, 60);
assert.equal((await open('/performers?row=サ&page=2')).length, 12);
assert.deepEqual(await row('他'), ['七瀬未詳', 'NOA', '＠ななし']);
assert.deepEqual((await row('ア')).slice(-2), ['石原詩織', 'エマ・ローレン'], '手作業とジャンルで海外になった人は行の後ろ');
assert.notEqual((await row('マ')).at(-1), '@MIO', '日本人の英字名は読みの位置');

for (const [q, expected] of [['月島', 4], ['ツキシマ', 4], ['つきしま　', 4], ['luna', 1], ['ｌｕｎａ', 1]]) {
  assert.equal((await open(`/performers?q=${encodeURIComponent(q)}`)).length, expected, q);
}
for (const q of ['%', '_', 'ぞんざいしない', '非表示', '出演作なし']) assert.deepEqual(await open(`/performers?q=${encodeURIComponent(q)}`), [], q);

// canonical と robots。行とページ送りは自分の URL、検索結果は noindex
const SITE = 'https://www.seihekilab.com';
const canonical = async () => {
  const links = page.locator('link[rel="canonical"]');
  return (await links.count()) ? decodeURIComponent(await links.getAttribute('href')) : null;
};
const noindex = () => page.locator('meta[name="robots"][content*="noindex"]').count();
for (const [path, expected] of [
  ['/performers', '/performers'],
  ['/performers?page=2', '/performers?page=2'],
  ['/performers?row=サ', '/performers?row=サ'],
  ['/performers?row=サ&page=2', '/performers?row=サ&page=2'],
]) {
  await open(path);
  assert.equal(await canonical(), SITE + expected, path);
  assert.equal(await noindex(), 0, path);
}
await open('/performers?q=%E6%9C%88%E5%B3%B6');
assert.equal(await canonical(), null);
assert.equal(await noindex(), 1);
for (const bad of ['?page=99', '?page=abc', '?page=0', '?row=x']) {
  assert.equal((await page.goto(`${APP}/performers${bad}`)).status(), 404, bad);
}
for (const [from, to] of [['?page=1', '/performers'], ['?row=%E3%82%B5&page=1', '/performers?row=%E3%82%B5']]) {
  const res = await page.request.get(`${APP}/performers${from}`, { maxRedirects: 0 });
  assert.equal(res.status(), 308, from);
  assert.equal(res.headers().location, to);
}
await open('/explore');
assert.equal(await noindex(), 1);

// フォーム送信と、検索結果のページ送り
await open('/performers?row=ア');
await page.fill('input[name="q"]', 'し');
await page.click('button[type="submit"]');
assert.equal((await names()).length, 60);
await page.click('text=次へ');
assert.equal((await names()).length, 4);
assert.match(decodeURIComponent(page.url()), /\?q=し&page=2$/);

await open('/performers');
await page.screenshot({ path: '/out/desktop.png' });
await page.setViewportSize({ width: 390, height: 844 });
await open('/performers?q=%E3%81%A4%E3%81%8D%E3%81%97%E3%81%BE');
await page.screenshot({ path: '/out/mobile-search.png' });
await browser.close();
console.log('e2e ok');
