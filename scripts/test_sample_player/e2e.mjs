import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const APP = 'http://app:3000';
const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
await context.addInitScript(() => localStorage.setItem('onboarding_done', '1'));
// テスト用の http では crypto.randomUUID が無い（本番は https なので存在する）
await context.addInitScript(() => { crypto.randomUUID ??= () => '00000000-0000-4000-8000-000000000000'; });
// 外部へは出さない。壊れた mp4 は 404、それ以外の mp4 は応答を返さず読み込み中のままにする
await context.route((url) => !['app', 'proxy'].includes(url.hostname), (route) => {
  const url = route.request().url();
  if (url.endsWith('broken.mp4')) return route.fulfill({ status: 404 });
  if (url.endsWith('.mp4')) return;
  if (url.includes('litevideo')) return route.fulfill({ contentType: 'text/html', body: '<p>player</p>' });
  return route.abort();
});
const page = await context.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));

// MGS のサンプルは自動再生せず、再生前の画像を押して初めて再生する
async function assertPlaysOnlyOnTap(scope, label) {
  const video = scope.locator('video');
  assert.equal(await video.evaluate((v) => v.autoplay), false, label);
  assert.equal(await video.evaluate((v) => v.paused), true, label);
  await scope.getByTestId('sample-overlay').click();
  await scope.getByTestId('sample-overlay').waitFor({ state: 'detached' });
  assert.equal(await video.evaluate((v) => v.paused), false, label);
}

for (const path of ['/grid', '/explore', '/list/test']) {
  const open = async (title) => {
    await page.goto(APP + path);
    // 公開リストはサンプルが無い作品を外部リンクにするため、モーダルを開かない
    // 公開リストの画像は遅延読み込み前は高さ 0 なので、カードのボタンを押す
    const card = path === '/list/test' ? `button:has(img[alt="${title}"])` : `img[alt="${title}"]:visible`;
    await page.locator(card).first().click();
  };
  const modal = page.locator('div.fixed.inset-0.z-50').last();

  for (const title of ['mgs-ok', 'mgs-nosource']) {
    await open(title);
    await modal.locator('video[src="https://sample.mgstage.com/sample/ok.mp4"]').waitFor();
    await assertPlaysOnlyOnTap(modal, `${path} ${title}`);
    assert.equal(await modal.locator('iframe').count(), 0, `${path} ${title}`);
  }

  await open('mgs-broken');
  await modal.getByText('サンプル動画を再生できません').waitFor();

  await open('fanza-ok');
  assert.match(await modal.locator('iframe').getAttribute('src'), /litevideo.*cid=abc001\//);
  await modal.getByTestId('sample-overlay').waitFor({ state: 'detached', timeout: 5000 });
  await page.screenshot({ path: `/out/${path.split('/')[1]}-fanza.png` });

  if (path !== '/list/test') {
    await open('fanza-nosample');
    await modal.getByText('サンプル動画はありません').waitFor();
    assert.equal(await modal.locator('iframe, video').count(), 0);
    await page.screenshot({ path: `/out/${path.split('/')[1]}-nosample.png` });
  }
  console.log(`ok ${path}`);
}
// スワイプは PC 版とスマホ版で部品が違うので、両方の幅で全作品を送って確認する
for (const [name, width, height] of [['swipe-pc', 1280, 900], ['swipe-sp', 390, 844]]) {
  await page.setViewportSize({ width, height });
  // 前の幅で残した作品を使わず、毎回最初から送る
  await page.evaluate(() => localStorage.removeItem('swipe_queue_v1'));
  await page.goto(APP + '/swipe');
  const main = page.locator('main');
  const show = (title) => main.getByRole('heading', { name: title, exact: true }).waitFor();
  const skip = () => page.getByRole('button', { name: 'スキップ' }).click();

  for (const title of ['mgs-ok', 'mgs-nosource']) {
    await show(title);
    await main.locator('video[src="https://sample.mgstage.com/sample/ok.mp4"]').waitFor();
    await assertPlaysOnlyOnTap(main, `${name} ${title}`);
    assert.equal(await main.locator('iframe').count(), 0, `${name} ${title}`);
    await skip();
  }
  await show('mgs-broken');
  await main.getByText('サンプル動画を再生できません').waitFor();
  await skip();

  await show('fanza-ok');
  assert.match(await main.locator('iframe').getAttribute('src'), /litevideo.*cid=abc001\//);
  await main.getByTestId('sample-overlay').waitFor({ state: 'detached', timeout: 5000 });
  await page.screenshot({ path: `/out/${name}-fanza.png` });
  await skip();

  await show('fanza-nosample');
  await main.getByText('サンプル動画はありません').waitFor();
  assert.equal(await main.locator('iframe, video').count(), 0);
  await page.screenshot({ path: `/out/${name}-nosample.png` });
  await skip();

  await show('fanza-vr');
  const vr = main.locator('a[data-aff-placement="swipe_vr_overlay"]');
  assert.match(await vr.getAttribute('href'), /^https:\/\/al\.fanza\.co\.jp\//);
  assert.equal(await main.locator('iframe, video').count(), 0);
  console.log(`ok /swipe ${name}`);
}
assert.deepEqual(errors, []);
await browser.close();
