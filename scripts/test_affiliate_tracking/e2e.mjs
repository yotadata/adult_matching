import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { chromium, devices } from 'playwright';

const bundle = await build({
  entryPoints: ['harness.tsx'],
  bundle: true,
  write: false,
  alias: { '@': './src' },
  define: { 'process.env.NODE_ENV': '"production"', 'process.env.NEXT_PUBLIC_GA_MEASUREMENT_ID': '"G-TEST"' },
  plugins: [{
    name: 'next-navigation-stub',
    setup(b) {
      b.onResolve({ filter: /^next\/navigation$/ }, () => ({ path: 'nav', namespace: 'stub' }));
      b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
        resolveDir: '.',
        contents: `import { useSyncExternalStore } from 'react';
          export const usePathname = () => useSyncExternalStore(
            (cb) => { window.addEventListener('popstate', cb); return () => window.removeEventListener('popstate', cb); },
            () => window.location.pathname);`,
      }));
    },
  }],
});
const js = bundle.outputFiles[0].text;

const browser = await chromium.launch();

async function open({ gtag = 'ok', device, path = '/videos/abc' } = {}) {
  const context = await browser.newContext(device ?? {});
  const attempted = [];
  await context.route('**/*', (route) => {
    const url = new URL(route.request().url());
    if (url.hostname !== 'harness.test') {
      attempted.push(url.href);
      return route.fulfill({ body: 'blocked' });
    }
    if (url.pathname === '/bundle.js') return route.fulfill({ contentType: 'text/javascript', body: js });
    const stub = gtag === 'ok'
      ? 'window.events=[];window.gtag=(...a)=>window.events.push(a)'
      : gtag === 'throws'
        ? 'window.events=[];window.gtag=()=>{throw new Error("blocked")}'
        : 'window.events=[]';
    return route.fulfill({ contentType: 'text/html', body: `<script>${stub}</script><div id="root"></div><script src="/bundle.js"></script>` });
  });
  const page = await context.newPage();
  await page.goto(`http://harness.test${path}`);
  await page.waitForSelector('#fanza');
  await page.waitForTimeout(400);
  const events = async (name) => (await page.evaluate(() => window.events)).filter((e) => e[1] === name).map((e) => e[2]);
  const popup = async (selector, options) => {
    const [p] = await Promise.all([context.waitForEvent('page'), page.click(selector, options)]);
    await p.waitForLoadState().catch(() => {});
    await p.close();
  };
  return { context, page, events, popup, attempted };
}

const results = [];
async function test(name, fn) {
  try {
    await fn();
    results.push(['PASS', name]);
  } catch (error) {
    results.push(['FAIL', name, error.message]);
  }
}

await test('流入元として扱われるパラメータ名は app_ を付けて送る', async () => {
  const { context, page, events } = await open();
  await page.click('#reserved');
  assert.deepEqual(await events('probe'), [{ login_status: 'anonymous', page_type: 'video', app_source: 'grid', app_medium: 'm', position: 1 }]);
  await context.close();
});

await test('表示はアフィリエイトリンクごとに1回（直リンクは数えない）', async () => {
  const t = await open();
  await t.page.click('#rerender');
  await t.page.waitForTimeout(300);
  const seen = await t.events('affiliate_impression');
  assert.deepEqual(seen.map((e) => [e.affiliate_provider, e.placement_id]), [['fanza', 'video_detail_main'], ['mgs', 'video_list_card']]);
  await t.context.close();
});

await test('FANZA / MGS のクリックがパラメータ付きで1回だけ送られ、URL は変わらない', async () => {
  const t = await open();
  await t.popup('#fanza');
  await t.popup('#mgs');
  const clicks = await t.events('affiliate_click');
  assert.equal(clicks.length, 2);
  assert.deepEqual(clicks[0], { login_status: 'anonymous', page_type: 'video', affiliate_provider: 'fanza', placement_id: 'video_detail_main', click_location: 'video_detail_main', link_id: 'al_redirect', measurement_version: '1' });
  assert.equal(clicks[1].affiliate_provider, 'mgs');
  assert.ok(t.attempted.includes('https://al.fanza.co.jp/?lurl=https%3A%2F%2Fvideo.dmm.co.jp%2Fav&af_id=test-990'));
  assert.ok(t.attempted.includes('https://www.mgstage.com/product/product_detail/X-1/?aff=TEST'));
  await t.context.close();
});

await test('ID なしの直リンクは別イベントになる', async () => {
  const t = await open();
  await t.popup('#direct');
  assert.equal((await t.events('affiliate_click')).length, 0);
  assert.equal((await t.events('untracked_store_click'))[0].link_id, 'direct');
  await t.context.close();
});

await test('中クリックは数え、右クリックは数えない', async () => {
  const t = await open();
  await t.page.click('#fanza', { button: 'right' });
  assert.equal((await t.events('affiliate_click')).length, 0);
  await t.page.click('#fanza', { button: 'middle' });
  assert.equal((await t.events('affiliate_click')).length, 1);
  await t.context.close();
});

await test('後から開いたモーダルの導線も計測する', async () => {
  const t = await open();
  await t.page.click('#open');
  await t.page.waitForTimeout(400);
  assert.ok((await t.events('affiliate_impression')).some((e) => e.placement_id === 'video_modal_main'));
  await t.context.close();
});

await test('SPA 遷移後は新しい page_type で数え直し、クリックは二重にならない', async () => {
  const t = await open();
  await t.page.evaluate(() => { history.pushState({}, '', '/list/token'); dispatchEvent(new PopStateEvent('popstate')); });
  await t.page.waitForTimeout(400);
  const seen = await t.events('affiliate_impression');
  assert.equal(seen.filter((e) => e.page_type === 'list').length, 2);
  await t.popup('#fanza');
  const clicks = await t.events('affiliate_click');
  assert.equal(clicks.length, 1);
  assert.equal(clicks[0].page_type, 'list');
  await t.context.close();
});

await test('女優×ジャンルは女優詳細と区別して初回と SPA 遷移の page_type を送る', async () => {
  const t = await open({ path: '/performers/p1/tags/t1/?page=2' });
  const config = async () => t.page.evaluate(() => window.events.filter((e) => e[0] === 'config').at(-1)[2]);
  try {
    assert.equal((await config()).page_type, 'performer_tag');
    assert.equal((await t.events('affiliate_impression')).filter((e) => e.page_type === 'performer_tag').length, 2);
    await t.page.click('#reserved');
    assert.equal((await t.events('probe')).at(-1).page_type, 'performer_tag');
    await t.page.evaluate(() => { history.pushState({}, '', '/performers/p1'); dispatchEvent(new PopStateEvent('popstate')); });
    await t.page.waitForTimeout(400);
    assert.equal((await config()).page_type, 'performer');
    await t.page.click('#reserved');
    assert.equal((await t.events('probe')).at(-1).page_type, 'performer');
    await t.page.evaluate(() => { history.pushState({}, '', '/performers/p1/tags/t1'); dispatchEvent(new PopStateEvent('popstate')); });
    await t.page.waitForTimeout(400);
    assert.equal((await config()).page_type, 'performer_tag');
    await t.page.click('#reserved');
    assert.equal((await t.events('probe')).at(-1).page_type, 'performer_tag');
  } finally {
    await t.context.close();
  }
});

await test('作品ページへの内部リンクは ID なしの select_item', async () => {
  const t = await open({ path: '/explore' });
  await t.page.click('#internal');
  assert.deepEqual(await t.events('select_item'), [{ login_status: 'anonymous', page_type: 'search', item_type: 'video' }]);
  await t.context.close();
});

await test('モバイル（タップ）でも計測できる', async () => {
  const t = await open({ device: devices['iPhone 13'] });
  const [p] = await Promise.all([t.context.waitForEvent('page'), t.page.tap('#fanza')]);
  await p.close();
  assert.equal((await t.events('affiliate_click')).length, 1);
  await t.context.close();
});

for (const gtag of ['missing', 'throws']) {
  await test(`gtag が ${gtag} でもリンクは開く`, async () => {
    const t = await open({ gtag });
    await t.popup('#fanza');
    assert.ok(t.attempted.some((u) => u.startsWith('https://al.fanza.co.jp/')));
    await t.context.close();
  });
}

await browser.close();
for (const r of results) console.log(r.join(' | '));
process.exit(results.some((r) => r[0] === 'FAIL') ? 1 : 0);
