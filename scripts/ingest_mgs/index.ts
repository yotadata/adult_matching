/**
 * ingest_mgs — MGS動画スクレイピング取り込みスクリプト
 *
 * 動作概要:
 *   1. MGS動画の一覧ページ（新着順）を巡回して product_id を収集
 *   2. 各作品の詳細ページから metaデータをスクレイピング
 *   3. Supabase の videos / tags テーブルへ upsert（出演者は既存の女優との紐づけのみ）
 *
 * 環境変数（docker/env/dev.env に追記）:
 *   MGS_AFFILIATE_ID   - MGSアフィリエイトID（?aff=XXX）
 *   GTE_RELEASE_DATE   - 取得開始日 (YYYY-MM-DD)。省略時は30日前
 *   LTE_RELEASE_DATE   - 取得終了日 (YYYY-MM-DD)。省略時は今日
 *   PAGE_LIMIT         - 最大ページ数（テスト用）。省略時は無制限
 *   SKIP_EXISTING      - '1' のとき DB に存在する作品をスキップ（デフォルト: 1）
 *   INGEST_MGS_DEBUG   - '1' のとき詳細ログ出力
 *   REQUEST_DELAY_MS   - リクエスト間の待機 ms（デフォルト: 800）
 *   DRY_RUN            - '1' のとき DB を読み書きせず、項目ごとの取得件数だけを出す
 *   DRY_RUN_LIMIT      - 試し実行で調べる作品数（デフォルト: 20、最大: 120）
 */
import axios from 'axios';
import * as cheerio from 'cheerio';
import { createClient } from '@supabase/supabase-js';
import ws from 'ws';
import * as dotenv from 'dotenv';
import { auditRun } from '../data_quality/ingestion.ts';
import { createCatalogWriter, writeVideo, type PreparedVideo } from '../data_quality/catalog-write.ts';
import { parseMgsDetail } from '../data_quality/mgs-detail.ts';
import { buildActressIndex, matchPerformerIds, type Actress, type ActressIndex } from './performerMatch.ts';
import { summarizeDryRun } from './dryRun.ts';
import { failureBreaker, HaltError, withRetry } from './retry.ts';

const defaultEnvPath = 'docker/env/dev.env';
const envFilePath =
  process.env.INGEST_MGS_ENV_FILE?.trim() || defaultEnvPath;
dotenv.config({ path: envFilePath });
console.log(`[ingest_mgs] Loaded environment from ${envFilePath}`);

// ── 環境変数 ──────────────────────────────────────────
const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL;
const supabaseAnonKey =
  process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || process.env.SUPABASE_ANON_KEY;
const supabaseServiceRoleKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
const mgsAffiliateId = process.env.MGS_AFFILIATE_ID ?? '';

if (!supabaseUrl || !supabaseAnonKey) {
  console.error('[ingest_mgs] Supabase URL or Anon Key is not set.');
  process.exit(1);
}

const supabaseKey = supabaseServiceRoleKey || supabaseAnonKey;
const supabase = createClient(supabaseUrl, supabaseKey, {
  auth: { persistSession: false },
  realtime: { transport: ws },
});
if (!supabaseServiceRoleKey) {
  console.warn(
    '[ingest_mgs] SUPABASE_SERVICE_ROLE_KEY not set. Falling back to anon key.',
  );
}

const debugLogs = process.env.INGEST_MGS_DEBUG === '1';
const skipExisting = process.env.SKIP_EXISTING !== '0'; // デフォルト: スキップする
const requestDelayMs = Number(process.env.REQUEST_DELAY_MS ?? '800');
const pageLimit = process.env.PAGE_LIMIT ? Number(process.env.PAGE_LIMIT) : Infinity;

// ── HTTP クライアント（年齢確認Cookie付き） ──────────────
const httpClient = axios.create({
  baseURL: 'https://www.mgstage.com',
  timeout: 15_000,
  headers: {
    'User-Agent':
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 ' +
      '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
    Accept:
      'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'ja,en-US;q=0.9,en;q=0.8',
    Cookie: 'mgs_agef=1', // 年齢確認突破
  },
});

// ── キャッシュ ─────────────────────────────────────────
let actressIndex: ActressIndex | null = null;

// ── ユーティリティ ─────────────────────────────────────
function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}

// 通信の失敗は試し直す。429 と 5xx は終了コード 3 にして、日ごとの実行も止める
async function get(url: string, config?: Parameters<typeof httpClient.get>[1]) {
  try {
    return await withRetry(() => httpClient.get(url, config));
  } catch (error) {
    if (error instanceof HaltError) process.exitCode = 3;
    throw error;
  }
}

// ── Supabase helpers ───────────────────────────────────
async function loadActressIndex(): Promise<ActressIndex> {
  if (actressIndex) return actressIndex;
  const actresses: Actress[] = [];
  let after = '';
  for (;;) {
    let query = supabase.from('performers').select('id, name')
      .not('fanza_actress_id', 'is', null).order('id').limit(1000);
    if (after) query = query.gt('id', after);
    const { data, error } = await query;
    if (error) throw new Error('Performer lookup failed');
    if (!data.length) break;
    actresses.push(...data);
    after = data[data.length - 1].id;
  }
  actressIndex = buildActressIndex(actresses);
  return actressIndex;
}

async function videoExists(externalId: string): Promise<boolean> {
  const { data, error } = await supabase
    .from('videos')
    .select('id')
    .eq('external_id', externalId)
    .maybeSingle();
  if (error) throw new Error('Existing-record lookup failed');
  return Boolean(data);
}

const writer = createCatalogWriter(supabase, new Map(), 'ingest_mgs');

// 出演者は既存の女優にだけ紐づけるので、名前を ID に解決してから渡す
async function insertVideoData(video: PreparedVideo, performerNames: string[]): Promise<boolean> {
  const performerIds = matchPerformerIds(performerNames, await loadActressIndex());
  const ok = await writeVideo(writer, { ...video, performers: [] }, performerIds);
  if (ok) {
    if (debugLogs) console.log('[ingest_mgs] record upserted');
    else process.stdout.write('.');
  }
  return ok;
}

// ── スクレイピング ─────────────────────────────────────

/**
 * 一覧ページから product_id のリストを取得
 * URL: /search/cSearch.php?sort=new&list_cnt=120&type=top&page=N&sale_start_range=YYYY.MM.DD-YYYY.MM.DD
 */
async function fetchListPage(page: number, gteDate: string, lteDate: string): Promise<string[]> {
  // YYYY-MM-DD → YYYY.MM.DD
  const from = gteDate.replace(/-/g, '.');
  const to = lteDate.replace(/-/g, '.');

  const params = new URLSearchParams({
    sort: 'new',
    list_cnt: '120',
    type: 'top',
    page: String(page),
    sale_start_range: `${from}-${to}`,
  });

  const url = `/search/cSearch.php?${params.toString()}`;
  if (debugLogs) console.log(`[ingest_mgs] GET ${url}`);

  let html: string;
  try {
    const res = await get(url);
    html = res.data as string;
  } catch (err: any) {
    console.error(`[ingest_mgs] fetch list page=${page} failed`);
    throw new Error('List request failed');
  }

  const $ = cheerio.load(html);
  const productIds: string[] = [];

  $('ul.product_list li.product_list_item h5 a, div.rank_list li h5 a').each((_, el) => {
    const href = $(el).attr('href') ?? '';
    const m = href.match(/\/product\/product_detail\/([^/]+)\//);
    if (m) productIds.push(m[1]);
  });

  if (debugLogs) console.log(`[ingest_mgs] page=${page} found ${productIds.length} products`);
  return productIds;
}

/**
 * 一覧ページから総作品数を取得（1ページ目のみ）
 */
async function fetchTotalCount(gteDate: string, lteDate: string): Promise<number> {
  const from = gteDate.replace(/-/g, '.');
  const to = lteDate.replace(/-/g, '.');
  const params = new URLSearchParams({
    sort: 'new', list_cnt: '120', type: 'top', page: '1',
    sale_start_range: `${from}-${to}`,
  });

  try {
    const res = await httpClient.get(`/search/cSearch.php?${params.toString()}`);
    const $ = cheerio.load(res.data as string);
    // "全XXX件" または "XXX件" 形式
    const text = $('div.search_result_count, p.result_count, .total_count').first().text();
    const m = text.match(/([\d,]+)\s*件/);
    if (m) return parseInt(m[1].replace(/,/g, ''), 10);
    // フォールバック: リストが空なら0
    return 0;
  } catch {
    return 0;
  }
}

/**
 * 詳細ページから動画メタデータをスクレイピング
 */
async function fetchProductDetail(productId: string) {
  const url = `/product/product_detail/${productId}/`;
  if (debugLogs) console.log(`[ingest_mgs] GET detail ${url}`);

  let html: string;
  try {
    const res = await get(url);
    html = res.data as string;
  } catch (err: any) {
    if (err instanceof HaltError) throw err;
    console.error(`[ingest_mgs] fetch detail ${productId} failed:`, err.message);
    return null;
  }

  const $ = cheerio.load(html);

  const video = parseMgsDetail($, productId, mgsAffiliateId);
  if (!video) {
    console.warn(`[ingest_mgs] parse failed for ${productId}; nothing written`);
    return null;
  }

  // サンプル動画URL取得（data-pid UUID → sampleRespons.php → MP4変換）
  const dataPid = $('[data-pid]').first().attr('data-pid') ?? null;
  let sampleVideoUrl: string | null = null;
  if (dataPid) {
    try {
      const sampleRes = await get(
        `/sampleplayer/sampleRespons.php?pid=${dataPid}`,
        { headers: { Referer: 'https://www.mgstage.com/' } },
      );
      const rawUrl: string | null =
        typeof sampleRes.data === 'object'
          ? (sampleRes.data as any).url ?? null
          : null;
      if (rawUrl) {
        // .ism/request?... → .mp4 に変換（MGSプレイヤーと同じロジック）
        sampleVideoUrl = rawUrl.replace(/\.ism\/request.*$/, '.mp4');
        if (debugLogs) console.log(`[ingest_mgs] sample url for ${productId}: ${sampleVideoUrl}`);
      }
    } catch (err: any) {
      // 取り込み済みは次の実行で飛ばすので、サンプル無しでは保存せず、作品ごと失敗にする
      if (err instanceof HaltError) throw err;
      console.error(`[ingest_mgs] sample fetch ${productId} failed:`, err.message);
      return null;
    }
  }

  Object.assign(video.values, { preview_video_url: sampleVideoUrl, sample_video_url: sampleVideoUrl });
  return video;
}

function dateRange() {
  const today = new Date();
  const fmt = (d: Date) => d.toISOString().split('T')[0];
  const lteDate = process.env.LTE_RELEASE_DATE?.trim() || fmt(today);
  let gteDate: string;
  if (process.env.GTE_RELEASE_DATE?.trim()) {
    gteDate = process.env.GTE_RELEASE_DATE.trim();
  } else {
    const d = new Date();
    d.setDate(today.getDate() - 30);
    gteDate = fmt(d);
  }
  return { gteDate, lteDate };
}

// ── 書き込まない試し実行 ───────────────────────────────
// 一覧の 1 ページ目から少数を調べる。DB には接続せず、取り込みの記録も残さない。
async function dryRun(gteDate: string, lteDate: string) {
  const limit = Math.min(Math.max(Number(process.env.DRY_RUN_LIMIT) || 20, 1), 120);
  const productIds = (await fetchListPage(1, gteDate, lteDate)).slice(0, limit);
  if (productIds.length === 0) throw new Error('Empty initial response');
  const details = [];
  let consecutiveFailures = 0;
  let outOfRange = 0;
  for (const productId of productIds) {
    await sleep(requestDelayMs);
    const detail = await fetchProductDetail(productId);
    details.push(detail);
    // 一覧の日付指定が効いているかを確かめる(指定外の作品があれば件数に出る)
    const day = detail?.values.product_released_at?.slice(0, 10);
    if (day && (day < gteDate || day > lteDate)) outOfRange++;
    consecutiveFailures = detail ? 0 : consecutiveFailures + 1;
    // 続けて失敗するときは、相手に負担をかけないように打ち切る
    if (consecutiveFailures >= 3) break;
  }
  console.log('[ingest_mgs] dry run ' + JSON.stringify({ ...summarizeDryRun(details), outOfRange }));
  // 打ち切りや全件失敗を成功にしない
  if (consecutiveFailures >= 3 || details.every((d) => !d)) throw new Error('Dry run aborted');
}

// ── メイン ─────────────────────────────────────────────
async function main() {
  const { gteDate, lteDate } = dateRange();

  console.log(`[ingest_mgs] 取得期間: ${gteDate} 〜 ${lteDate}`);
  console.log(`[ingest_mgs] skipExisting=${skipExisting} pageLimit=${pageLimit} delay=${requestDelayMs}ms`);
  if (!mgsAffiliateId) {
    console.warn('[ingest_mgs] MGS_AFFILIATE_ID が未設定です。アフィリエイトURLなしで取り込みます。');
  }

  let page = 1;
  let totalSuccess = 0;
  let totalSkip = 0;
  let totalFailure = 0;
  let totalFetched = 0;
  const seen = new Set<string>();
  const tripped = failureBreaker();
  // 打ち切りは終了コード 3 にして、日ごとの実行も止める
  const check = (ok: boolean) => {
    if (!tripped(ok)) return;
    process.exitCode = 3;
    throw new HaltError('Too many consecutive failures');
  };

  while (page <= pageLimit) {
    const productIds = await fetchListPage(page, gteDate, lteDate);

    if (productIds.length === 0) {
      if (page === 1) throw new Error('Empty initial response: completion cannot be verified');
      console.log(`\n[ingest_mgs] page=${page} 件数0のため終了`);
      break;
    }

    // 範囲外のページに前のページと同じ一覧が返っても、繰り返さない
    if (productIds.every((id) => seen.has(id))) break;
    productIds.forEach((id) => seen.add(id));

    console.log(`\n[ingest_mgs] page=${page} / ${productIds.length}件処理開始`);

    for (const productId of productIds) {
      const externalId = `mgs_${productId}`;

      // 既存チェック
      if (skipExisting && await videoExists(externalId)) {
        if (debugLogs) console.log(`[ingest_mgs] skip existing: ${externalId}`);
        totalSkip++;
        // 離れた位置の失敗を連続と数えない
        check(true);
        continue;
      }

      await sleep(requestDelayMs);

      totalFetched++;
      const detail = await fetchProductDetail(productId);
      if (!detail) {
        totalFailure++;
        check(false);
        continue;
      }

      const ok = await insertVideoData(detail, detail.performers);
      if (ok) totalSuccess++; else totalFailure++;
      check(ok);
    }

    page++;
  }

  console.log(
    `\n[ingest_mgs] 完了 success=${totalSuccess} skip=${totalSkip} failure=${totalFailure} fetched=${totalFetched}`,
  );
  return { success: totalSuccess, failure: totalFailure, fetched: totalFetched, skipped: totalSkip, incomplete: page > pageLimit };
}

const run = process.env.DRY_RUN === '1'
  ? () => { const { gteDate, lteDate } = dateRange(); return dryRun(gteDate, lteDate); }
  : () => auditRun('mgs', 'ingest', main);

run().catch(() => {
  console.error('[ingest_mgs] run failed');
  if (process.exitCode !== 3) process.exitCode = 1;
});

