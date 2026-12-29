// 合成した HTML での確認。実際のページの形はまだ見ていない
import assert from 'node:assert/strict';
import test from 'node:test';
import { run, readTargets } from './fetch.mjs';
import { disallowed, parsePage } from './parse.mjs';

const robots = 'User-Agent: *\nDisallow: /basket/\nDisallow: */?key=*\nDisallow: */list/?*|*\n\nUser-Agent: Google-Extended\nDisallow: /\n';
const page = (d, m) => `<title>作品</title><table><tr><th>配信品番：</th><td>${d}</td></tr><tr><th>メーカー品番：</th><td>${m}</td></tr></table>`;
const res = (status, body = '', headers = {}) => ({ status, text: async () => body, headers: new Headers(headers) });

const go = async (targets, pages) => {
  const rows = [], calls = [], sleeps = [];
  const stopped = await run({
    targets, record: (r) => rows.push(r), sleep: async (ms) => sleeps.push(ms), intervalMs: 1,
    fetchFn: async (url) => { calls.push(url); return url.endsWith('robots.txt') ? res(200, robots) : pages(url, calls.length); },
  });
  return { stopped, rows, calls, sleeps };
};
const t = (id, expected = null) => ({ floor: 'av', id, expected });

test('欄の値を取り出す', () => {
  const p = parsePage(page('5529id00016', '29ID-016'));
  assert.equal(p.deliveryCode, '5529id00016');
  assert.equal(p.makerCode, '29ID-016');
  assert.equal(parsePage(page('a1', '----')).makerCode, null);
  assert.equal(parsePage('<script>"メーカー品番"</script>').labelOnlyInScript, true);
});

test('robots.txt は * の指定だけを見る', () => {
  assert.equal(disallowed(robots, '/av/content/?id=a1'), false);
  assert.equal(disallowed(robots, '/basket/x'), true);
  assert.equal(disallowed(robots, '/av/?key=1'), true);
});

test('期待値と比べ、間隔は 3 秒以上あける', async () => {
  const r = await go([t('a1', 'A-001'), t('b1', 'B-002')], (url) => res(200, page(url.split('=')[1], 'A-001')));
  assert.equal(r.stopped, null);
  assert.deepEqual(r.rows.map((x) => x.status), ['ok_matches', 'ok_differs']);
  assert.ok(r.sleeps.every((ms) => ms >= 3000));
});

test('403、429、年齢確認はその場で止める', async () => {
  for (const answer of [res(403), res(429), res(302, '', { location: 'https://www.dmm.co.jp/age_check/=/?rurl=x' }), res(200, '<title>年齢確認 - FANZA</title>')]) {
    const r = await go([t('a1'), t('b1')], () => answer);
    assert.ok(r.stopped);
    assert.equal(r.calls.length, 2);
  }
});

test('読めないページが 5 件続いたら止める', async () => {
  const r = await go(['1', '2', '3', '4', '5', '6', '7'].map((i) => t('a' + i)), () => res(200, '<title>x</title>'));
  assert.equal(r.rows.length, 5);
  assert.ok(r.stopped);
});

test('多くても 20 件', async () => {
  const many = Array.from({ length: 30 }, (_, i) => t('a' + i));
  const r = await go(many, (url) => res(200, page(url.split('=')[1], 'A-001')));
  assert.equal(r.rows.length, 20);
});

test('対象の一覧を読む', () => {
  assert.deepEqual(readTargets('# x\nav a1 A-001\namateur b1\n'), [
    { floor: 'av', id: 'a1', expected: 'A-001' }, { floor: 'amateur', id: 'b1', expected: null }]);
});

test('1 件ごとに必ず待ってから読み、転送は追わない', async () => {
  const log = [];
  await run({
    targets: [t('a1'), t('a2')], record: () => {}, intervalMs: 5000,
    sleep: async (ms) => log.push(`sleep ${ms}`),
    fetchFn: async (url, opts) => {
      assert.equal(opts.redirect, 'manual');
      log.push('get');
      return url.endsWith('robots.txt') ? res(200, robots) : res(200, page(url.split('=')[1], 'A-001'));
    },
  });
  assert.deepEqual(log, ['get', 'sleep 5000', 'get', 'sleep 5000', 'get']);
});

test('CAPTCHA と、題名に出ない年齢確認もその場で止める', async () => {
  for (const answer of [res(503, '<div class="g-recaptcha"></div>'), res(200, '<title>FANZA</title><div class="captcha"></div>'), res(200, '<title>FANZA</title><a href="/age_check/">はい</a>')]) {
    const r = await go([t('a1'), t('b1')], () => answer);
    assert.ok(r.stopped);
    assert.equal(r.calls.length, 2);
  }
});

test('robots.txt で断られた、または読めないときは作品を読まない', async () => {
  for (const robotsAnswer of [() => res(200, 'User-agent: *\nDisallow: /av/\n'), () => res(503), () => { throw new TypeError('x'); }]) {
    const calls = [];
    const stopped = await run({ targets: [t('a1')], record: () => {}, sleep: async () => {}, fetchFn: async (url) => { calls.push(url); return robotsAnswer(); } });
    assert.ok(stopped);
    assert.equal(calls.length, 1);
  }
});

test('通信の失敗が 5 件続いたら止め、負の件数指定は無視する', async () => {
  const failed = await go(['1', '2', '3', '4', '5', '6'].map((i) => t('a' + i)), () => { throw new TypeError('x'); });
  assert.equal(failed.rows.length, 5);
  const rows = [];
  await run({ targets: Array.from({ length: 30 }, (_, i) => t('a' + i)), limit: -1, record: (r) => rows.push(r), sleep: async () => {},
    fetchFn: async (url) => (url.endsWith('robots.txt') ? res(200, robots) : res(200, page(url.split('=')[1], 'A-001'))) });
  assert.equal(rows.length, 20);
});

test('年齢確認済みの Cookie は作品ページにだけ送る', async () => {
  const sent = [];
  await run({
    targets: [t('a1')], record: () => {}, sleep: async () => {},
    fetchFn: async (url, opts) => {
      sent.push([url.endsWith('robots.txt'), opts.headers.cookie]);
      return url.endsWith('robots.txt') ? res(200, robots) : res(200, page('a1', 'A-001'));
    },
  });
  assert.deepEqual(sent, [[true, undefined], [false, 'age_check_done=1']]);
});
