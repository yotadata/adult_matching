// 通信なし。ブラウザの通信はすべて見本の応答に差し替える。実際のページの形はまだ見ていない
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import test, { after } from 'node:test';
import { chromium } from 'playwright';
import { LAUNCH_ARGS, run } from './render.mjs';

const browser = await chromium.launch();
after(() => browser.close());

const robots = 'User-agent: *\nDisallow: /basket/\n';
const rendered = (id, code) => `<title>作品</title><div id="x"></div>
<img src="https://pics.dmm.co.jp/a.jpg"><script src="https://tracker.example/t.js"></script>
<script>setTimeout(() => { document.getElementById('x').innerHTML =
  '<table><tr><th>配信品番：</th><td>${id}</td></tr><tr><th>メーカー品番：</th><td>${code}</td></tr></table>'; }, 300);</script>`;
const targets = (n) => Array.from({ length: n }, (_, i) => ({ floor: 'av', id: 'a' + i, expected: 'A-001' }));

const go = async (respond, opts = {}) => {
  const context = await browser.newContext();
  const seen = [], rows = [], sleeps = [];
  await context.route('**/*', (route) => {
    seen.push(route.request());
    const url = new URL(route.request().url());
    return route.fulfill({ contentType: 'text/html; charset=utf-8', status: 200, body: '', ...respond(url) });
  });
  const stopped = await run({ targets: targets(2), context, robots, record: (r) => rows.push(r), sleep: async (ms) => sleeps.push(ms), intervalMs: 1, waitMs: 2000, ...opts });
  const cookies = await context.cookies();
  await context.close();
  return { stopped, rows, seen, sleeps, cookies };
};
const workPage = (url) => url.pathname.endsWith('/content/');

test('描画後の値を読み、画像と DMM 以外への通信は出さない', async () => {
  const r = await go((url) => (workPage(url) ? { body: rendered(url.searchParams.get('id'), 'A-001') } : {}));
  assert.equal(r.stopped, null);
  assert.deepEqual(r.rows.map((x) => [x.status, x.makerCode]), [['ok_matches', 'A-001'], ['ok_matches', 'A-001']]);
  assert.ok(r.seen.every((q) => new URL(q.url()).hostname === 'video.dmm.co.jp'));
  assert.deepEqual(r.rows[0].blocked, ['tracker.example']);
  assert.deepEqual(r.sleeps, [3000, 3000]);
  assert.deepEqual(r.cookies.map((c) => [c.name, c.value, c.domain]), [['age_check_done', '1', 'video.dmm.co.jp']]);
});

test('多くても 5 件', async () => {
  const r = await go((url) => ({ body: rendered(url.searchParams.get('id'), 'A-001') }), { targets: targets(9), limit: 100 });
  assert.equal(r.rows.length, 5);
});

test('拒否、CAPTCHA、年齢確認は 1 件目で止める', async () => {
  const answers = [
    [() => ({ status: 403 }), 'refused'],
    [() => ({ status: 429 }), 'refused'],
    [(url) => (url.pathname === '/api' ? { status: 429 } : { body: '<title>x</title><script>fetch("/api")</script>' }), 'refused'],
    [() => ({ status: 503, body: '<p>CAPTCHA を解いてください</p>' }), 'captcha'],
    [() => ({ body: '<title>FANZA</title><p>年齢認証</p>' }), 'age_check'],
    [(url) => (url.pathname.startsWith('/age_check') ? {} : { body: '<script>location.href="/age_check/"</script>' }), 'age_check'],
  ];
  for (const [respond, status] of answers) {
    const r = await go(respond);
    assert.ok(r.stopped, status);
    assert.deepEqual(r.rows.map((x) => x.status), [status]);
  }
});

test('欄が出ないときは not_rendered、robots で断られたら読まない', async () => {
  const empty = await go(() => ({ body: '<title>x</title><p>本文</p>' }));
  assert.deepEqual(empty.rows.map((x) => x.status), ['not_rendered', 'not_rendered']);
  const denied = await go(() => ({}), { robots: 'User-agent: *\nDisallow: /av/\n' });
  assert.ok(denied.stopped);
  assert.equal(denied.seen.length, 0);
});

test('別の作品が出たら other_work にする', async () => {
  const r = await go((url) => (workPage(url) ? { body: rendered('zzz999', 'A-001') } : {}));
  assert.deepEqual(r.rows.map((x) => x.status), ['other_work', 'other_work']);
});

test('起動の指定で、DMM 以外へは転送でもつながらない', async () => {
  let hits = 0;
  const server = createServer((req, res) => { hits += 1; res.end('ok'); });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/`;
  const limited = await chromium.launch({ args: LAUNCH_ARGS });
  try {
    const page = await limited.newPage();
    await assert.rejects(page.goto(url, { timeout: 5000 }));
    assert.equal(hits, 0);
    // 指定がなければ同じ URL につながる
    await (await browser.newPage()).goto(url);
    assert.ok(hits > 0);
  } finally {
    await limited.close();
    server.close();
  }
});
