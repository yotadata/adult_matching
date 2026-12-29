// 通信なし。ブラウザの通信と DB は見本に差し替える
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import test, { after } from 'node:test';
import { chromium } from 'playwright';
import { createApi } from './api.mjs';
import { LAUNCH_ARGS, run } from './daily.mjs';

const browser = await chromium.launch();
after(() => browser.close());

const HOST = 'https://video.dmm.co.jp';
const robots = 'User-agent: *\nDisallow: /basket/\n';
const fields = (d, m) => `<table><tr><th>配信品番：</th><td>${d}</td></tr><tr><th>メーカー品番：</th><td>${m}</td></tr></table>`;
const rendered = (d, m) => `<title>作品</title><link rel="stylesheet" href="/a.css"><img src="/a.jpg"><div id="x"></div>
<script src="/app.js"></script><script src="https://tracker.example/t.js"></script>
<script>setTimeout(() => { document.getElementById('x').innerHTML = '${fields(d, m)}'; }, 200);</script>`;
const targets = (n) => Array.from({ length: n }, (_, i) => ({ video_id: 'v' + i, external_id: 'a' + i, source: i % 2 ? 'FANZA_AMATEUR' : 'FANZA', attempts: i }));

const go = async (respond, opts = {}, n = 2) => {
  const context = await browser.newContext();
  const seen = [], codes = [], checks = [], sleeps = [], asked = [], scripts = [];
  await context.route('**/*', (route) => {
    seen.push(route.request().url());
    const url = new URL(route.request().url());
    return route.fulfill({ contentType: 'text/html; charset=utf-8', status: 200, body: '', ...respond(url) });
  });
  const api = {
    addDelivery: async () => { asked.push('add'); return 3; },
    targets: async (limit) => { asked.push(limit); return targets(n); },
    saveCode: async (r) => codes.push(r),
    saveCheck: async (r) => checks.push(r),
  };
  const result = await run({
    api, context, robots, apply: true, log: () => {}, sleep: async (ms) => sleeps.push(ms), intervalMs: 1, waitMs: 1500,
    fetchScript: async (route) => { scripts.push(route.request().url()); return { status: () => 200, headers: () => ({ 'content-type': 'text/javascript' }), body: async () => Buffer.from('') }; },
    ...opts,
  });
  const cookies = await context.cookies();
  await context.close();
  return { ...result, seen, codes, checks, sleeps, asked, scripts, cookies };
};
const id = (url) => url.searchParams.get('id');
const work = (maker) => (url) => ({ body: rendered(id(url), maker) });

test('読めた値を保存し、要るものだけを 1 回ずつ取る', async () => {
  const r = await go(work('AB-001'));
  assert.equal(r.stopped, null);
  assert.deepEqual(r.codes.map((c) => [c.video_id, c.id_type, c.value, c.source, c.source_url]), [
    ['v0', 'maker', 'AB-001', 'fanza_page', `${HOST}/av/content/?id=a0`],
    ['v1', 'maker', 'AB-001', 'fanza_page', `${HOST}/amateur/content/?id=a1`]]);
  assert.deepEqual(r.checks.map((c) => [c.status, c.attempts]), [['ok', 1], ['ok', 2]]);
  assert.deepEqual(r.asked, ['add', 1000]);
  assert.deepEqual(r.scripts, [`${HOST}/app.js`]);
  assert.ok(r.seen.every((u) => u.startsWith(`${HOST}/`) && !/\.(css|jpg)$/.test(u)), r.seen.join(' '));
  assert.equal(r.requests, 3);
  assert.deepEqual(r.sleeps, [3000, 3000]);
  assert.deepEqual(r.cookies.map((c) => [c.name, c.value, c.domain]), [['age_check_done', '1', 'video.dmm.co.jp']]);
});

test('欄がない、別の作品、ページがない、は値を保存せず記録だけする', async () => {
  for (const [respond, status] of [
    [work('----'), 'no_field'],
    [() => ({ body: rendered('zzz', 'AB-001') }), 'other_work'],
    [() => ({ status: 404 }), 'not_found'],
    [() => ({ body: '<title>x</title>' }), 'not_rendered'],
  ]) {
    const r = await go(respond);
    assert.deepEqual(r.codes, [], status);
    assert.deepEqual(r.checks.map((c) => c.status), [status, status]);
  }
});

test('拒否、CAPTCHA、年齢確認は 1 件目で止め、何も記録しない', async () => {
  for (const respond of [
    () => ({ status: 403 }), () => ({ status: 429 }),
    (url) => (url.pathname === '/api' ? { status: 429 } : { body: '<script>fetch("/api")</script>' }),
    () => ({ status: 503, body: '<p>CAPTCHA</p>' }),
    () => ({ body: '<p>年齢認証</p>' }),
    (url) => (url.pathname.startsWith('/age_check') ? {} : { body: '<script>location.href="/age_check/"</script>' }),
  ]) {
    const r = await go(respond);
    assert.ok(r.stopped);
    assert.deepEqual([r.codes, r.checks], [[], []]);
    assert.equal(r.sleeps.length, 1);
  }
});

test('読めないページは 5 件、ページがない作品は 20 件続いたら止める', async () => {
  const bad = await go(() => ({ status: 500 }), {}, 8);
  assert.equal(bad.checks.length, 5);
  assert.ok(bad.stopped);
  const gone = await go(() => ({ status: 404 }), {}, 25);
  assert.equal(gone.checks.length, 20);
  assert.ok(gone.stopped);
});

test('APPLY でなければ書かない。robots で断られたら読まない。件数は 1000 まで', async () => {
  const dry = await go(work('AB-001'), { apply: false, limit: 5000 });
  assert.deepEqual([dry.codes, dry.checks, dry.asked], [[], [], [20]]);
  const denied = await go(work('AB-001'), { robots: 'User-agent: *\nDisallow: /av/\n' });
  assert.ok(denied.stopped);
  assert.equal(denied.seen.length, 0);
});

test('起動の指定で、DMM 以外へは転送でもつながらない', async () => {
  let hits = 0;
  const server = createServer((req, res) => { hits += 1; res.end('ok'); });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/`;
  const limited = await chromium.launch({ args: LAUNCH_ARGS });
  try {
    await assert.rejects((await limited.newPage()).goto(url, { timeout: 5000 }));
    assert.equal(hits, 0);
    await (await browser.newPage()).goto(url);
    assert.ok(hits > 0);
  } finally {
    await limited.close();
    server.close();
  }
});

test('DB の時間切れは 1 回だけやり直し、ほかの失敗はやり直さない', async () => {
  const answer = (ok, body) => ({ ok, status: ok ? 200 : 500, text: async () => body });
  const api = (answers) => { let calls = 0; return { calls: () => calls, ...createApi('http://x', 'k', async () => answers[calls++]) }; };
  const timeout = answer(false, '{"code":"57014"}');
  const once = api([timeout, answer(true, '[]')]);
  assert.deepEqual(await once.targets(1), []);
  const twice = api([timeout, timeout]);
  await assert.rejects(twice.targets(1), /57014/);
  assert.equal(twice.calls(), 2);
  const other = api([answer(false, '{"code":"42501"}')]);
  await assert.rejects(other.addDelivery(), /42501/);
  assert.equal(other.calls(), 1);
});
