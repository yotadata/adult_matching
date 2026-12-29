// FANZA の作品ページをブラウザで描画して、メーカー品番を video_identifiers に足す。
// 決まり: 1 件ずつ間をあける。拒否・CAPTCHA・年齢確認では止める。HTML と作品名は保存しない。
import { pathToFileURL } from 'node:url';
import { createApi } from './api.mjs';
import { disallowed, parsePage } from './parse.mjs';

const ORIGIN = 'https://video.dmm.co.jp';
export const MAX_LIMIT = 1000; // 運営者の承認は 1 日 1,000 件まで（2026-12-29）。上げるときは承認を取り直す。1 日の合計は DB の関数が数える
export const DRY_LIMIT = 20; // 書かない実行は記録が残らず 1 日の合計に入らないので、少なくする
const NEEDED = ['document', 'script', 'xhr', 'fetch']; // 欄の表示に使うものだけ通す
const isDmm = (host) => /(^|\.)dmm\.(co\.jp|com)$/.test(host);
// route は転送先の要求を捕まえないので、DMM 以外は名前解決の段階でもつながらないようにする
export const LAUNCH_ARGS = ['--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE dmm.co.jp, EXCLUDE *.dmm.co.jp, EXCLUDE dmm.com, EXCLUDE *.dmm.com'];

/**
 * 表示に使わないものと DMM 以外は止める。同じ URL の script は 1 回だけ取って使い回し、通信を減らす。
 * route を使うとブラウザのキャッシュが効かないので、自分で持つ
 */
export async function prepare(context, stats, fetchScript = (route) => route.fetch({ maxRedirects: 0 })) {
  const scripts = new Map();
  await context.addCookies([{ name: 'age_check_done', value: '1', domain: 'video.dmm.co.jp', path: '/', secure: true }]);
  await context.route('**/*', async (route) => {
    const req = route.request();
    const type = req.resourceType();
    if (!NEEDED.includes(type) || !isDmm(new URL(req.url()).hostname)) return route.abort();
    if (type !== 'script') { stats.requests += 1; return route.fallback(); }
    const cached = scripts.get(req.url());
    if (cached) return route.fulfill(cached);
    stats.requests += 1;
    try {
      const res = await fetchScript(route);
      const answer = { status: res.status(), headers: res.headers(), body: await res.body() };
      if (answer.status === 200) scripts.set(req.url(), answer);
      return await route.fulfill(answer);
    } catch {
      return route.abort().catch(() => {});
    }
  });
}

async function readPage(context, url, waitMs) {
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
    return {
      http: res?.status() ?? null,
      finalUrl: new URL(page.url()),
      text: await page.locator('body').innerText().catch(() => ''),
      title: await page.title(),
      parsed: parsePage(await page.content()),
      captchaFrame: await page.locator('iframe[src*="captcha"]:visible').count(),
      refused,
    };
  } finally {
    await page.close();
  }
}

/** 1 件の結果を分類する。stop があれば、そこで全体を止める */
export function classify(id, got) {
  const { http, finalUrl, text, title, parsed, refused, captchaFrame } = got;
  const { deliveryCode, makerCode } = parsed;
  const noFields = !deliveryCode && !makerCode;
  if (refused) return { stop: `HTTP ${refused} が返った` };
  if (captchaFrame || /captcha/i.test(title) || (noFields && /captcha|ロボットではありません/i.test(text))) return { stop: 'CAPTCHA が返った' };
  if (/age_check/.test(finalUrl.href) || /年齢確認|年齢認証/.test(title) || (noFields && /年齢確認|年齢認証/.test(text))) return { stop: '年齢確認の画面が返った' };
  if (http === 404) return { status: 'not_found' };
  if (finalUrl.origin !== ORIGIN || http !== 200) return { status: 'error' };
  if (!deliveryCode) return { status: 'not_rendered' };
  // 配信品番が対象と同じページの値だけを保存する
  if (deliveryCode !== id) return { status: 'other_work' };
  return makerCode && /[0-9A-Za-z]/.test(makerCode) ? { status: 'ok', makerCode } : { status: 'no_field' };
}

export async function run({ api, context, robots, apply, sleep, log, intervalMs = 5000, waitMs = 20000, limit = MAX_LIMIT, fetchScript }) {
  const wait = Math.max(3000, intervalMs || 5000);
  const stats = { requests: 0 };
  const count = {};
  const done = (stopped) => ({ stopped, count, requests: stats.requests });
  await prepare(context, stats, fetchScript);

  if (apply) log(`配信品番を追加: ${await api.addDelivery()} 行`);
  const cap = apply ? MAX_LIMIT : DRY_LIMIT;
  const targets = await api.targets(Math.min(limit, cap));

  let failures = 0, missing = 0;
  for (const t of targets.slice(0, cap)) {
    const path = `/${t.source === 'FANZA_AMATEUR' ? 'amateur' : 'av'}/content/?id=${encodeURIComponent(t.external_id)}`;
    if (disallowed(robots, path)) return done(`robots.txt で断られている: ${path}`);
    await sleep(wait);

    let result;
    try {
      result = classify(t.external_id, await readPage(context, ORIGIN + path, waitMs));
    } catch (e) {
      result = { status: 'error' };
      log(`失敗 ${t.external_id}: ${e.name}`);
    }
    if (result.stop) return done(result.stop);

    const { status, makerCode } = result;
    count[status] = (count[status] ?? 0) + 1;
    if (apply) {
      const now = new Date().toISOString();
      if (status === 'ok') {
        await api.saveCode({ video_id: t.video_id, id_type: 'maker', value: makerCode, source: 'fanza_page', source_url: ORIGIN + path, checked_at: now });
      }
      await api.saveCheck({ video_id: t.video_id, status, attempts: t.attempts + 1, checked_at: now });
    } else {
      log(`${status}  ${t.external_id}  ${makerCode ?? '-'}`);
    }

    failures = ['ok', 'no_field', 'not_found'].includes(status) ? 0 : failures + 1;
    missing = status === 'not_found' ? missing + 1 : 0;
    if (failures >= 5) return done('読めないページが 5 件続いた');
    if (missing >= 20) return done('ページがない作品が 20 件続いた');
  }
  return done(null);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const { SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, APPLY, LIMIT, INTERVAL_MS } = process.env;
  if (!SUPABASE_URL || !SUPABASE_SERVICE_ROLE_KEY) throw new Error('SUPABASE_URL と SUPABASE_SERVICE_ROLE_KEY を指定する');
  const limit = Number(LIMIT || 5);
  if (!Number.isInteger(limit) || limit < 1 || limit > MAX_LIMIT) throw new Error(`LIMIT は 1〜${MAX_LIMIT}`);

  const { chromium } = await import('playwright');
  const browser = await chromium.launch({ args: LAUNCH_ARGS });
  try {
    // ブラウザの名前は偽らず、用途の名前を足す
    const probe = await browser.newPage();
    const ua = `${await probe.evaluate(() => navigator.userAgent)} product-code-check/1.0`;
    await probe.close();
    const res = await fetch(`${ORIGIN}/robots.txt`, { redirect: 'manual', headers: { 'user-agent': ua }, signal: AbortSignal.timeout(30000) });
    if (res.status !== 200) throw new Error(`robots.txt を読めない（HTTP ${res.status}）`);
    const context = await browser.newContext({ userAgent: ua, locale: 'ja-JP', serviceWorkers: 'block' });
    const { stopped, count, requests } = await run({
      api: createApi(`${SUPABASE_URL}/rest/v1`, SUPABASE_SERVICE_ROLE_KEY),
      context,
      robots: await res.text(),
      apply: APPLY === '1',
      sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
      log: (m) => console.log(m),
      intervalMs: Number(INTERVAL_MS),
      limit,
    });
    const total = Object.values(count).reduce((a, b) => a + b, 0);
    console.log(`結果: ${JSON.stringify(count)}、通信は 1 件あたり約 ${total ? Math.round(requests / total) : 0} 件${APPLY === '1' ? '' : '（DB には書いていない）'}`);
    if (stopped) {
      console.error(`中止: ${stopped}`);
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
}
