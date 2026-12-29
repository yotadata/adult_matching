// 本番ビルドしたアプリを架空データで表示して確認する。外部への通信はすべて遮断する
import assert from 'node:assert/strict';
import { chromium, devices } from 'playwright';

const APP = 'http://app:3000';
const BASE = '/performers/00000000-0000-4000-9000-000000000001';
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkWF5fDwAC1wF4vIzq3QAAAABJRU5ErkJggg==', 'base64');
const PLACEMENTS = ['performer_costars', 'performer_similar', 'performer_similar_videos'];

const html = await (await fetch(APP + BASE)).text();
assert.ok(html.includes('基準の出演作'), '出演作の一覧');
if (process.argv.includes('--fallback')) {
  assert.ok(!html.includes('data-rec-placement'), 'RPC がなければ回遊枠を出さない');
  console.log('PASS | RPC が失敗しても女優ページは表示できる');
  process.exit(0);
}
for (const p of PLACEMENTS) assert.ok(html.includes(`data-rec-placement="${p}"`), `SSR ${p}`);
assert.match(html, /<title>[^<]*の出演AV動画一覧（[0-9]{4}(〜[0-9]{4})?年/, '10 作品未満の title は配信時期から');
assert.match(html, /<meta name="description" content="[^"]*全[0-9,]+作品を掲載/, 'description には作品数');
assert.match(html, /<meta name="description" content="[^"]*主なジャンルは/, 'description に主なジャンル');
assert.ok(html.includes('きじゅんじょゆう'), '読み仮名');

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
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), '横スクロールが出ない');

  // 後から差し込む区分は、差し込み中の一瞬だけ DOM に 2 つ見えることがある。落ち着いてから 1 つだけかを確かめる
  await page.waitForLoadState('networkidle');
  await page.waitForTimeout(1000);
  for (const p of PLACEMENTS) assert.equal(await page.locator(`[data-rec-placement="${p}"]`).count(), 1, `1 つだけ ${p}`);
  for (const p of PLACEMENTS) {
    await page.locator(`[data-rec-placement="${p}"]`).scrollIntoViewIfNeeded();
    await page.waitForTimeout(400);
  }
  // 回遊枠は後から差し込まれるので、見えるのを確認してから撮る
  for (const p of PLACEMENTS) assert.ok(await page.locator(`[data-rec-placement="${p}"]`).isVisible(), `表示 ${p}`);
  const card = await page.locator('[data-rec-placement="performer_similar"] a > div').first().boundingBox();
  // 枠がつぶれていないことと、作品カード共通の横長（3:2）であることを確認する
  assert.ok(card.width > 80 && Math.abs(card.width / card.height - 1.5) < 0.05, `女優の画像枠は横長 3:2（実際 ${card.width}x${card.height}）`);
  await page.screenshot({ path: `/out/${name}.png`, fullPage: true });
  const events = async (n) => (await page.evaluate(() => (window.dataLayer ?? []).map((a) => Array.from(a)))).filter((a) => a[0] === 'event' && a[1] === n).map((a) => a[2]);
  assert.deepEqual((await events('recommendation_view')).map((v) => v.placement_id).sort(), [...PLACEMENTS].sort());

  await page.locator('[data-rec-placement="performer_similar"] a').first().click();
  await page.waitForURL('**/performers/00000000-0000-4000-9000-000000000003');
  await page.getByRole('heading', { level: 1, name: '近い女優 の出演動画' }).waitFor();
  const [click] = await events('recommendation_click');
  assert.deepEqual([click.placement_id, click.destination_type, click.page_type], ['performer_similar', 'performer', 'performer']);
  assert.deepEqual(errors, []);
  console.log(`PASS | ${name}: 横幅・計測・次の女優への遷移`);
  await context.close();
}
await browser.close();
