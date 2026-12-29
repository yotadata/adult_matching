// FANZA の作品ページをブラウザで描画して、配信品番とメーカー品番を読む 5 件の試行。
// 決まりの案は PR 471。DB には書かず、HTML も作品名も保存しない。
import { appendFileSync, mkdirSync, readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { readTargets } from './fetch.mjs';
import { disallowed, parsePage } from './parse.mjs';

const ORIGIN = 'https://video.dmm.co.jp';
const MAX_LIMIT = 5; // 運営者の承認は描画の試行 5 件まで（2026-12-29）。上げるときは承認を取り直す
const isDmm = (host) => /(^|\.)dmm\.(co\.jp|com)$/.test(host);
// route は転送先の要求を捕まえないので、DMM 以外は名前解決の段階でもつながらないようにする
export const LAUNCH_ARGS = ['--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE dmm.co.jp, EXCLUDE *.dmm.co.jp, EXCLUDE dmm.com, EXCLUDE *.dmm.com'];

/** 画像・動画・フォントと DMM 以外への通信は止める */
export async function prepare(context, stats) {
  await context.addCookies([{ name: 'age_check_done', value: '1', domain: 'video.dmm.co.jp', path: '/', secure: true }]);
  context.on('request', (req) => {
    const { hostname } = new URL(req.url());
    if (req.redirectedFrom() && !isDmm(hostname)) stats.blocked.add(hostname);
  });
  await context.route('**/*', (route) => {
    const req = route.request();
    const { hostname } = new URL(req.url());
    if (['image', 'media', 'font'].includes(req.resourceType())) return route.abort();
    if (!isDmm(hostname)) { stats.blocked.add(hostname); return route.abort(); }
    stats.requests += 1;
    return route.fallback();
  });
}

async function readOne(context, url, waitMs) {
  const page = await context.newPage();
  let refused = null;
  page.on('response', (r) => {
    if ([403, 429].includes(r.status()) && isDmm(new URL(r.url()).hostname)) refused = r.status();
  });
  try {
    const res = await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 30000 });
    // 欄が出るか、別の画面へ移るまで待つ
    await page.waitForFunction(
      () => /age_check/.test(location.href) || /メーカー品番[\s\S]{0,5}[0-9A-Za-z-]/.test(document.body?.innerText ?? ''),
      null, { timeout: waitMs },
    ).catch(() => {});
    const finalUrl = new URL(page.url());
    const text = await page.locator('body').innerText().catch(() => '');
    const title = await page.title();
    const parsed = parsePage(await page.content());
    const captchaFrame = await page.locator('iframe[src*="captcha"]:visible').count();
    return { http: res?.status() ?? null, finalUrl, text, title, parsed, refused, captchaFrame };
  } finally {
    await page.close();
  }
}

export async function run({ targets, context, robots, record, sleep, intervalMs = 5000, waitMs = 20000, limit = MAX_LIMIT }) {
  const wait = Math.max(3000, intervalMs || 5000);
  const stats = { requests: 0, blocked: new Set() };
  await prepare(context, stats);

  let failures = 0;
  for (const t of targets.slice(0, limit > 0 ? Math.min(limit, MAX_LIMIT) : MAX_LIMIT)) {
    const path = `/${t.floor}/content/?id=${t.id}`;
    if (disallowed(robots, path)) return `robots.txt で断られている: ${path}`;
    await sleep(wait);

    stats.requests = 0;
    stats.blocked.clear();
    const started = Date.now();
    const row = { id: t.id, floor: t.floor, url: ORIGIN + path, expected: t.expected, checkedAt: new Date().toISOString() };
    let got;
    try {
      got = await readOne(context, row.url, waitMs);
    } catch (e) {
      record({ ...row, status: 'network_error', detail: e.name });
      if (++failures >= 5) return '失敗が 5 件続いた';
      continue;
    }
    const { http, finalUrl, text, title, parsed, refused, captchaFrame } = got;
    const { deliveryCode, makerCode, hasLabel } = parsed;
    Object.assign(row, { http, seconds: Math.round((Date.now() - started) / 1000), requests: stats.requests, blocked: [...stats.blocked] });
    const noFields = !deliveryCode && !makerCode;
    const stop = (status, reason) => { record({ ...row, status }); return reason; };

    if (refused) return stop('refused', `HTTP ${refused} が返った`);
    if (captchaFrame || /captcha/i.test(title) || (noFields && /captcha|ロボットではありません/i.test(text))) return stop('captcha', 'CAPTCHA が返った');
    if (/age_check/.test(finalUrl.href) || /年齢確認|年齢認証/.test(title) || (noFields && /年齢確認|年齢認証/.test(text))) return stop('age_check', '年齢確認の画面が返った');

    let status;
    if (finalUrl.origin !== ORIGIN) status = 'redirect';
    else if (http !== 200) status = 'http_error';
    else if (deliveryCode && deliveryCode !== t.id) status = 'other_work';
    else if (makerCode) status = !t.expected ? 'ok' : makerCode === t.expected ? 'ok_matches' : 'ok_differs';
    else status = hasLabel ? 'label_without_value' : 'not_rendered';
    record({ ...row, status, deliveryCode, makerCode });
    failures = status.startsWith('ok') ? 0 : failures + 1;
    if (failures >= 5) return '読めないページが 5 件続いた';
  }
  return null;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const { chromium } = await import('playwright');
  const out = '/out';
  mkdirSync(out, { recursive: true });
  const file = `${out}/render-${new Date().toISOString().replace(/[:.]/g, '-')}.jsonl`;
  const browser = await chromium.launch({ args: LAUNCH_ARGS });
  try {
    // ブラウザの名前は偽らず、用途の名前を足す
    const probe = await browser.newPage();
    const ua = `${await probe.evaluate(() => navigator.userAgent)} product-code-check/1.0`;
    await probe.close();
    const robotsRes = await fetch(`${ORIGIN}/robots.txt`, { redirect: 'manual', headers: { 'user-agent': ua }, signal: AbortSignal.timeout(30000) });
    let stopped;
    if (robotsRes.status !== 200) stopped = `robots.txt を読めない（HTTP ${robotsRes.status}）`;
    else {
      const context = await browser.newContext({ userAgent: ua, locale: 'ja-JP', serviceWorkers: 'block' });
      stopped = await run({
        targets: readTargets(readFileSync(new URL('./targets.txt', import.meta.url), 'utf8')),
        context,
        robots: await robotsRes.text(),
        sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
        intervalMs: Number(process.env.INTERVAL_MS),
        limit: Number(process.env.LIMIT),
        record: (row) => {
          appendFileSync(file, JSON.stringify(row) + '\n');
          console.log([row.status, row.id, `配信=${row.deliveryCode ?? '-'}`, `メーカー=${row.makerCode ?? '-'}`, row.http ?? '-', `${row.seconds ?? '-'}秒`, `通信${row.requests ?? '-'}件`].join('  '));
          if (!row.status.startsWith('ok') && row.blocked?.length) console.log(`  止めた通信先: ${row.blocked.join(' ')}`);
        },
      });
    }
    console.log(stopped ? `中止: ${stopped}` : '完了');
  } finally {
    await browser.close();
  }
}
