// 対象（JSON 1 行 = {video_id, code, external_id, title, maker}、標準入力）の公式ページを 1 件ずつ確認し、
// 結果を <保存先>/results.jsonl に足す。確認できた行は、タブ区切りで標準出力に出す。
// 使い方: node confirm.mjs <保存先>   環境変数: LIMIT（今回取得する件数）、INTERVAL_MS（取得の間隔）
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { judge, pageUrl, parsePage } from './judge.mjs';

export const MAX_LIMIT = 1000;
export const MIN_INTERVAL_MS = 3000;
const MAX_CONSECUTIVE_ERRORS = 5;

const key = (r) => `${r.video_id} ${r.code} ${r.external_id}`;

async function fetchPage(url, fetchImpl) {
  const res = await fetchImpl(url, {
    headers: { 'user-agent': 'product-code-check/1.0' },
    signal: AbortSignal.timeout(30_000),
    redirect: 'manual',
  });
  // 拒否や制限の応答が来たら、続けない
  if (res.status === 403 || res.status === 429) throw Object.assign(new Error(`HTTP ${res.status}`), { fatal: true });
  if (res.status === 404) return { notFound: true };
  if (res.status !== 200) throw new Error(`HTTP ${res.status}`);
  const page = parsePage(await res.text());
  if (!page) throw new Error('作品ページの形が読めない');
  return page;
}

/** 未確認の対象を limit 件まで確認する。通信などの失敗は記録せず、次の実行で取り直す */
export async function confirm(targets, done, { limit, interval, fetchImpl = fetch, save, sleep, log }) {
  const seen = new Set(done.map(key));
  const queue = targets.filter((t) => !seen.has(key(t)) && pageUrl(t.maker, t.code)).slice(0, limit);
  const results = [];
  let errors = 0;
  let stopped = null;
  for (const [i, t] of queue.entries()) {
    if (i) await sleep(interval);
    const url = pageUrl(t.maker, t.code);
    try {
      const page = await fetchPage(url, fetchImpl);
      const result = {
        video_id: t.video_id, code: t.code, external_id: t.external_id, maker: t.maker,
        status: judge(t, page), url, checked_at: new Date().toISOString(),
        page_codes: page.codes, page_cids: page.digitalCids, page_title: page.title,
      };
      save(result);
      results.push(result);
      errors = 0;
    } catch (e) {
      log(`失敗 ${url}: ${e.message}`);
      errors += 1;
      if (e.fatal || errors >= MAX_CONSECUTIVE_ERRORS) {
        stopped = e.fatal ? e.message : `失敗が ${errors} 件続いた`;
        break;
      }
    }
  }
  return { results, stopped };
}

/** 今の対象と同じ内容で確認できた行を、load_sql.sh の入力にする */
export function confirmedRows(targets, results) {
  const current = new Set(targets.map(key));
  return results
    .filter((r) => r.status.startsWith('confirmed_') && current.has(key(r)))
    .map((r) => [r.video_id, r.code, r.external_id, r.url, r.checked_at].join('\t'));
}

async function main(dir) {
  const limit = Number(process.env.LIMIT || 200);
  const interval = Number(process.env.INTERVAL_MS || 5000);
  if (!Number.isInteger(limit) || limit < 0 || limit > MAX_LIMIT) throw new Error(`LIMIT は 0〜${MAX_LIMIT}`);
  if (!(interval >= MIN_INTERVAL_MS)) throw new Error(`INTERVAL_MS は ${MIN_INTERVAL_MS} 以上`);

  const targets = [];
  for await (const line of createInterface({ input: process.stdin })) {
    if (line.startsWith('{')) targets.push(JSON.parse(line));
  }
  const file = `${dir}/results.jsonl`;
  const done = existsSync(file) ? readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [];

  const { results, stopped } = await confirm(targets, done, {
    limit,
    interval,
    save: (r) => appendFileSync(file, `${JSON.stringify(r)}\n`),
    sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
    log: (m) => console.error(m),
  });

  const count = {};
  for (const r of results) count[r.status] = (count[r.status] ?? 0) + 1;
  console.error(`対象 ${targets.length} 件、今回の確認 ${results.length} 件: ${JSON.stringify(count)}`);
  if (stopped) {
    console.error(`中止: ${stopped}`);
    process.exitCode = 1;
    return;
  }
  for (const row of confirmedRows(targets, [...done, ...results])) console.log(row);
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv[2]);
