import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const APP = 'http://app:3000';
const MOCK = 'http://proxy:8000';
const calls = async () => (await fetch(`${MOCK}/_calls`)).json();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await chromium.launch();
for (const [name, width, height] of [['pc', 1280, 900], ['sp', 390, 844]]) {
  const open = async (reset) => {
    await fetch(`${MOCK}/${reset}`);
    const context = await browser.newContext({ viewport: { width, height } });
    await context.addInitScript(() => localStorage.setItem('onboarding_done', '1'));
    // テスト用の http では crypto.randomUUID が無い（本番は https なので存在する）
    await context.addInitScript(() => { crypto.randomUUID ??= () => '00000000-0000-4000-8000-000000000000'; });
    await context.route((url) => !['app', 'proxy'].includes(url.hostname), (route) => route.abort());
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto(`${APP}/swipe`);
    const show = (n) => page.locator('main').getByRole('heading', { name: `work-${n}`, exact: true }).waitFor();
    const skip = () => page.getByRole('button', { name: 'スキップ' }).click();
    return { context, page, errors, show, skip };
  };

  {
    const { context, page, errors, show, skip } = await open('_reset');
    await show(1);
    for (let n = 2; n <= 3; n++) { await skip(); await show(n); }
    await sleep(500);
    assert.equal((await calls()).length, 1, `${name}: 残り6枚では先読みしない`);
    await skip();
    await show(4); // 残り5枚
    await sleep(2500); // 先読みの応答を待つ
    let log = await calls();
    assert.equal(log.length, 2, `${name}: 残り5枚で1回だけ先読みする`);
    assert.equal(log[1].excludeIds.length, 8, `${name}: 受け取り済みの8件を除外に送る`);
    await show(4); // 先読みで表示中の作品が変わらない
    for (let n = 5; n <= 9; n++) { await skip(); await show(n); }
    assert.equal(await page.getByRole('status', { name: 'Loading videos' }).count(), 0, `${name}: 待ちが出ない`);
    assert.deepEqual(errors, []);
    await context.close();
  }

  {
    // 応答より速く送りきった場合は、読み込み表示のあと続きが出る
    const { context, errors, show, skip } = await open('_reset');
    await show(1);
    for (let n = 2; n <= 8; n++) { await skip(); await show(n); }
    await skip();
    await show(9);
    assert.equal((await calls()).length, 2, `${name}: 送りきっても取得は重ならない`);
    assert.deepEqual(errors, []);
    await context.close();
  }

  {
    // 先読みが失敗しても呼び続けず、送りきったら取り直す
    const { context, errors, show, skip } = await open('_reset-fail');
    await show(1);
    for (let n = 2; n <= 4; n++) { await skip(); await show(n); }
    await sleep(2500);
    assert.equal((await calls()).length, 2, `${name}: 失敗後に繰り返さない`);
    for (let n = 5; n <= 8; n++) { await skip(); await show(n); }
    await skip();
    await show(17); // 3回目の呼び出しの1件目
    assert.equal((await calls()).length, 3, name);
    assert.deepEqual(errors, []);
    await context.close();
  }
  console.log(`ok ${name}`);
}
await browser.close();
