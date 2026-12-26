import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const APP = 'http://app:3000';
const browser = await chromium.launch();
const page = await (await browser.newContext({ javaScriptEnabled: false, viewport: { width: 1280, height: 900 } })).newPage();
const names = () => page.locator('a[href^="/performers/"] span').allTextContents();
const open = async (path) => { assert.equal((await page.goto(APP + path)).status(), 200, path); return names(); };

const all = await open('/performers');
assert.deepEqual(all.slice(0, 4), ['あいだ飛鳥', '@YOU', 'ガッキー', '河北彩花'], '五十音順');
assert.match(await page.textContent('body'), /全 80 人/);
const tail = await open('/performers?page=2');
assert.deepEqual(tail.slice(-4), ['渡辺まお', 'AIKA', '漢字不明子', '＠読み不明'], '読み不明は末尾、記号は最後');

assert.deepEqual(await open('/performers?row=ア'), ['あいだ飛鳥', '@YOU']);
assert.deepEqual(await open('/performers?row=カ'), ['ガッキー', '河北彩花']);
assert.deepEqual(await open('/performers?row=サ').then((n) => [n.length, n.includes('JULIA')]), [60, false]);
assert.deepEqual((await open('/performers?row=サ&page=2')).includes('JULIA'), true);
assert.deepEqual(await open('/performers?row=ヤ'), ['吉高寧々']);
assert.deepEqual(await open('/performers?row=他'), ['AIKA', '漢字不明子', '＠読み不明']);

for (const [q, expected] of [['吉高', '吉高寧々'], ['ヨシタカ', '吉高寧々'], ['よしたか ねね', '吉高寧々'], ['julia', 'JULIA'], ['ｊｕｌｉａ', 'JULIA'], ['かわきた', '河北彩花']]) {
  assert.deepEqual(await open(`/performers?q=${encodeURIComponent(q)}`), [expected], q);
}
for (const q of ['%', '_', 'ぞんざいしない', '非表示', '出演作なし']) assert.deepEqual(await open(`/performers?q=${encodeURIComponent(q)}`), [], q);

// フォーム送信と、検索結果のページ送り
await open('/performers?row=ア');
await page.fill('input[name="q"]', '佐藤');
await page.click('button[type="submit"]');
assert.equal((await names()).length, 60);
await page.click('text=次へ');
assert.equal((await names()).length, 10);
assert.match(decodeURIComponent(page.url()), /\?q=佐藤&page=2$/);

await open('/performers');
await page.screenshot({ path: '/out/desktop.png' });
await page.setViewportSize({ width: 390, height: 844 });
await open('/performers?q=%E3%82%88%E3%81%97');
await page.screenshot({ path: '/out/mobile-search.png' });
await browser.close();
console.log('e2e ok');
