// FANZA の作品ページを 1 件ずつ読み、配信品番とメーカー品番を記録する。
// 1 件ずつ 3 秒以上あけ、拒否・CAPTCHA・年齢確認では止める（決まりの案は PR 471）。DB には書かず、HTML も作品名も保存しない。
import { appendFileSync, mkdirSync, readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { disallowed, parsePage } from './parse.mjs';

const ORIGIN = 'https://video.dmm.co.jp';
const UA = 'product-code-check/1.0';
const MAX_LIMIT = 20; // 試行なので 20 件まで
// 18 歳以上と申告する Cookie。運営者の承認は 20 件の試行に限る（2026-12-29）。上限を上げるときは承認を取り直す
const AGE_COOKIE = 'age_check_done=1';

export const readTargets = (text) => text.split('\n')
  .filter((l) => l.trim() && !l.startsWith('#'))
  .map((l) => { const [floor, id, expected = null] = l.trim().split(/\s+/); return { floor, id, expected }; });

export async function run({ targets, fetchFn, record, sleep, intervalMs = 5000, limit = MAX_LIMIT }) {
  const wait = Math.max(3000, intervalMs || 5000);
  const get = (url, headers = {}) => fetchFn(url, { redirect: 'manual', headers: { 'user-agent': UA, ...headers }, signal: AbortSignal.timeout(30000) });

  let robotsRes, robots;
  try {
    robotsRes = await get(`${ORIGIN}/robots.txt`);
    robots = robotsRes.status === 200 ? await robotsRes.text() : '';
  } catch (e) {
    return `robots.txt を読めない（${e.name}）`;
  }
  if (robotsRes.status !== 200) return `robots.txt を読めない（HTTP ${robotsRes.status}）`;

  let failures = 0;
  for (const t of targets.slice(0, limit > 0 ? Math.min(limit, MAX_LIMIT) : MAX_LIMIT)) {
    const path = `/${t.floor}/content/?id=${t.id}`;
    if (disallowed(robots, path)) return `robots.txt で断られている: ${path}`;
    await sleep(wait);

    const row = { id: t.id, floor: t.floor, url: ORIGIN + path, expected: t.expected, checkedAt: new Date().toISOString() };
    let res, html = '';
    try {
      res = await get(row.url, { cookie: AGE_COOKIE });
      if (res.status < 300 || res.status >= 400) html = await res.text();
    } catch (e) {
      record({ ...row, status: 'network_error', detail: e.name });
      if (++failures >= 5) return '失敗が 5 件続いた';
      continue;
    }
    row.http = res.status;

    if (res.status === 403 || res.status === 429) {
      record({ ...row, status: 'refused' });
      return `HTTP ${res.status} が返った`;
    }
    if (res.status >= 300 && res.status < 400) {
      const location = res.headers.get('location') ?? '';
      const age = /age[_-]?check/i.test(location);
      // 転送先の問い合わせ文字列は記録しない
      record({ ...row, status: age ? 'age_check' : 'redirect' });
      // Cookie を送っても年齢確認になる場合は、それ以上は試さない。ほかの転送も追わない
      if (age) return '年齢確認の画面に転送された';
      if (++failures >= 5) return '失敗が 5 件続いた';
      continue;
    }
    if (res.status !== 200 && /captcha/i.test(html)) {
      record({ ...row, status: 'captcha' });
      return 'CAPTCHA が返った';
    }
    if (res.status !== 200) {
      record({ ...row, status: 'http_error' });
      if (++failures >= 5) return '失敗が 5 件続いた';
      continue;
    }

    const page = parsePage(html);
    const info = { ...row, deliveryCode: page.deliveryCode, makerCode: page.makerCode };
    const noFields = !page.deliveryCode && !page.makerCode;
    if (/captcha/i.test(page.title) || (noFields && /captcha/i.test(html))) {
      record({ ...info, status: 'captcha' });
      return 'CAPTCHA が返った';
    }
    if (/年齢確認|年齢認証/.test(page.title) || (noFields && /年齢確認|年齢認証|age_check/.test(html))) {
      record({ ...info, status: 'age_check' });
      return '年齢確認の画面が返った';
    }
    let status;
    if (page.deliveryCode && page.deliveryCode !== t.id) status = 'other_work';
    else if (page.makerCode) status = 'ok';
    else if (page.hasLabel) status = 'label_without_value';
    else status = page.labelOnlyInScript ? 'only_in_script' : 'not_in_html';
    if (status === 'ok' && t.expected) status = page.makerCode === t.expected ? 'ok_matches' : 'ok_differs';
    record({ ...info, status });
    failures = status.startsWith('ok') ? 0 : failures + 1;
    if (failures >= 5) return '読めないページが 5 件続いた';
  }
  return null;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const out = '/out';
  mkdirSync(out, { recursive: true });
  const file = `${out}/results-${new Date().toISOString().replace(/[:.]/g, '-')}.jsonl`;
  const stopped = await run({
    targets: readTargets(readFileSync(new URL('./targets.txt', import.meta.url), 'utf8')),
    fetchFn: fetch,
    sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
    intervalMs: Number(process.env.INTERVAL_MS),
    limit: Number(process.env.LIMIT),
    record: (row) => {
      appendFileSync(file, JSON.stringify(row) + '\n');
      console.log([row.status, row.id, row.makerCode ?? '-', row.http ?? '-'].join('  '));
    },
  });
  console.log(stopped ? `中止: ${stopped}` : '完了');
}
