import axios from 'axios';
import { createClient } from '@supabase/supabase-js';
import ws from 'ws';
import * as dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';
import { auditRun } from '../data_quality/ingestion.ts';
import { createCatalogWriter, replaceRankings, writeVideo } from '../data_quality/catalog-write.ts';
import { mapFanzaItem } from '../data_quality/fanza-item.ts';
import { paginate } from '../data_quality/paginate.ts';
import { makeGuardedFetch } from '../data_quality/load-guard.mjs';
const guarded = process.env.INGEST_GUARD === '1';
let lastFanzaRequest=0;

const defaultEnvPath = 'docker/env/dev.env';
const envFilePath = process.env.INGEST_FANZA_ENV_FILE && process.env.INGEST_FANZA_ENV_FILE.trim().length > 0
  ? process.env.INGEST_FANZA_ENV_FILE
  : defaultEnvPath;
dotenv.config({ path: envFilePath });
console.log(`[ingest_fanza] Loaded environment from ${envFilePath}`);

const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL;
const supabaseAnonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || process.env.SUPABASE_ANON_KEY;
const supabaseServiceRoleKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
const fanzaApiId = process.env.FANZA_API_ID;
// API用とリンク用でアフィリエイトIDを分離（後方互換のためFANZA_AFFILIATE_IDも許容）
const fanzaApiAffiliateId = process.env.FANZA_API_AFFILIATE_ID || process.env.FANZA_AFFILIATE_ID;
const fanzaLinkAffiliateId = process.env.FANZA_LINK_AFFILIATE_ID || process.env.FANZA_AFFILIATE_ID;

if (!supabaseUrl || !supabaseAnonKey) {
  console.error('Supabase URL or Anon Key is not set.');
  process.exit(1);
}

if (!fanzaApiId || !fanzaApiAffiliateId) {
  console.error('FANZA_API_ID or FANZA_API_AFFILIATE_ID is not set. Set it in docker/env/dev.env');
  process.exit(1);
}

const supabaseKey = supabaseServiceRoleKey || supabaseAnonKey;
if (!supabaseKey) {
  console.error('No Supabase key found. Set SUPABASE_SERVICE_ROLE_KEY or NEXT_PUBLIC_SUPABASE_ANON_KEY.');
  process.exit(1);
}

const supabase = createClient(supabaseUrl, supabaseKey, {
  auth: { persistSession: false },
  realtime: { transport: ws },
  ...(guarded ? {global: {fetch: makeGuardedFetch()}} : {}),
});
if (!supabaseServiceRoleKey) {
  console.warn('[ingest_fanza] SUPABASE_SERVICE_ROLE_KEY not set. Falling back to anon key; RLS-protected tables may reject inserts.');
}
const csvTagGroupMap = new Map<string, string>();

(() => {
  try {
    const csvPath = path.join(process.cwd(), 'docs', 'dmm_genres.csv');
    const raw = fs.readFileSync(csvPath, 'utf-8').trim();
    const lines = raw.split(/\r?\n/);
    for (const line of lines.slice(1)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const withoutQuotes = trimmed.replace(/^"|"$/g, '');
      const cells = withoutQuotes.split('","');
      if (cells.length < 2) continue;
      const [groupName, tagName] = cells;
      if (tagName) csvTagGroupMap.set(tagName, groupName);
    }
    console.log(`[ingest_fanza] Loaded ${csvTagGroupMap.size} tag->group mappings from docs/dmm_genres.csv`);
  } catch (error) {
    console.warn('[ingest_fanza] Failed to load docs/dmm_genres.csv. Missing file or unreadable?', error);
  }
})();

async function fetchFanzaApiItems(queryParams: Record<string, any>, service = 'digital', floor = 'videoa') {
  const apiUrl = 'https://api.dmm.com/affiliate/v3/ItemList';
  const params = {
    api_id: fanzaApiId,
    affiliate_id: fanzaApiAffiliateId,
    site: 'FANZA',
    service,
    floor,
    output: 'json',
    ...queryParams,
  };
  console.log(`[ingest_fanza] API params service=${service} floor=${floor} hits=${params.hits} offset=${params.offset} sort=${params.sort} gte=${params.gte_date ?? '-'} lte=${params.lte_date ?? '-'}`);

  try {
    if(guarded) {
      await new Promise(r=>setTimeout(r,Math.max(0,lastFanzaRequest+2000-Date.now())));
      lastFanzaRequest=Date.now();
    }
    const response = await axios.get(apiUrl, { params, ...(guarded ? {timeout:20000} : {}) });
    const result = response.data?.result;
    if (!result || !Number.isSafeInteger(Number(result.total_count)) || Number(result.total_count) < 0 || (result.status !== undefined && Number(result.status) !== 200) ||
        (!Array.isArray(result.items) && Number(result.total_count) !== 0)) {
      throw new Error('Invalid API result');
    }
    return { ...result, items: result.items ?? [] };
  } catch (error: any) {
    console.error(`Error fetching data from FANZA API:`, error.message);
    throw new Error('FANZA API request failed');
  }
}

const writer = createCatalogWriter(supabase, csvTagGroupMap, 'ingest_fanza');

function normalizeApiDate(input: string | undefined, boundary: 'start' | 'end'): string | undefined {
  if (!input) return undefined;
  const cleaned = input.trim();
  if (!cleaned) return undefined;
  let year: number, month: number, day: number;
  if (/^\d{8}$/.test(cleaned)) {
    year = Number(cleaned.slice(0, 4));
    month = Number(cleaned.slice(4, 6));
    day = Number(cleaned.slice(6, 8));
  } else if (/^\d{4}-\d{2}-\d{2}$/.test(cleaned)) {
    year = Number(cleaned.slice(0, 4));
    month = Number(cleaned.slice(5, 7));
    day = Number(cleaned.slice(8, 10));
  } else {
    console.warn(`[ingest_fanza] Unsupported date format "${input}".`);
    return cleaned;
  }
  const hh = boundary === 'start' ? '00' : '23';
  const mm = boundary === 'start' ? '00' : '59';
  const ss = boundary === 'start' ? '00' : '59';
  return `${String(year).padStart(4, '0')}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}T${hh}:${mm}:${ss}`;
}

// RECONCILE=1 は、取り込み済みの日を読み直して、後から追加された作品だけを登録する
const reconcile = process.env.RECONCILE === '1';

async function missingItems(items: any[]): Promise<any[]> {
  const ids = items.map((item) => item.content_id).filter(Boolean);
  const { data, error } = await supabase.from('videos').select('external_id').in('external_id', ids);
  if (error) throw new Error('Existing-record lookup failed');
  const existing = new Set(data.map((row: any) => row.external_id));
  return items.filter((item) => !existing.has(item.content_id));
}

async function ingestSource(
  service: string,
  floor: string,
  source: string,
  gteReleaseDate: string,
  lteReleaseDate: string,
) {
  console.log(`\n[ingest_fanza] === Starting source: ${source} (${service}/${floor}) ===`);
  const hits = 100;
  let successCount = 0;
  let failureCount = 0;
  let skippedCount = 0;

  const pages = await paginate({
    pageSize: hits,
    fetchPage: (offset) => {
      const query: Record<string, any> = { hits, offset, sort: '-date' };
      const apiGteDate = normalizeApiDate(gteReleaseDate, 'start');
      const apiLteDate = normalizeApiDate(lteReleaseDate, 'end');
      if (apiGteDate) query.gte_date = apiGteDate;
      if (apiLteDate) query.lte_date = apiLteDate;
      return fetchFanzaApiItems(query, service, floor);
    },
    idOf: (item) => item.content_id,
    handlePage: async (items) => {
      const targets = reconcile ? await missingItems(items) : items;
      // 取り込み済みで書かなかった作品も「処理できた」に数える
      successCount += items.length - targets.length;
      skippedCount += items.length - targets.length;
      for (const item of targets) {
        const mapped = mapFanzaItem(item, source, fanzaLinkAffiliateId);
        let written = false;
        if (mapped) written = await writeVideo(writer, mapped);
        else console.error('[ingest_fanza] item rejected: content_id or title is missing');
        if (written) successCount++; else {
          failureCount++;
          // 応答の欠けた作品は数えて次へ進み、DB への書き込み失敗は監視付きの実行では止める
          if (guarded && mapped) throw new Error('Ingestion stopped after failed database write');
        }
      }
    },
  });
  console.log(`[ingest_fanza] fetched ${pages.fetched} / ${pages.total} (unique ${pages.unique}, skipped ${skippedCount})`);

  return { success: successCount, failure: failureCount, fetched: pages.fetched, skipped: skippedCount, total: pages.total, incomplete: !pages.complete };
}

async function updateRankings() {
  console.log('[ingest_fanza] === Starting ranking update ===');
  const rankingSources = [
    { service: 'digital', floor: 'videoa', source: 'fanza_videoa' },
    { service: 'digital', floor: 'videoc', source: 'fanza_videoc' },
    // アニメはランキングからも除外
    // { service: 'digital', floor: 'anime',  source: 'fanza_anime'  },
  ];
  const hits = 100;
  const maxRank = 500;
  const updatedAt = new Date().toISOString();
  let written = 0;

  for (const { service, floor, source } of rankingSources) {
    console.log(`\n[ingest_fanza] Fetching rankings: ${service}/${floor}`);

    // 今回取得したランキングデータを収集
    const rows: { source: string; rank: number; external_id: string; video_id: string | null; updated_at: string }[] = [];
    let rank = 1;
    let expected = 0;

    for (let offset = 1; offset <= maxRank; offset += hits) {
      const result = await fetchFanzaApiItems({ hits, offset, sort: 'rank' }, service, floor);
      if (offset === 1) expected = Math.min(maxRank, Number(result.total_count));
      if (!result.items.length) {
        if (offset <= Math.min(maxRank, Number(result.total_count))) throw new Error('Incomplete ranking response');
        break;
      }

      for (const item of result.items) {
        if (!item.content_id) { rank++; continue; }

        // video_id を external_id から解決
        const { data: video, error: lookupError } = await supabase
          .from('videos')
          .select('id')
          .eq('external_id', item.content_id)
          .maybeSingle();

        if (lookupError) throw new Error('Ranking record lookup failed');
        rows.push({
          source,
          rank,
          external_id: item.content_id,
          video_id: video?.id ?? null,
          updated_at: updatedAt,
        });
        rank++;
      }
    }

    if (rows.length === 0 || rows.length !== expected) throw new Error('Incomplete ranking response; previous data retained');
    const { error: replaceError } = await replaceRankings(supabase, source, rows);
    if (replaceError) throw new Error('Ranking replace failed');

    written += rows.length;
    console.log(`[ingest_fanza] Rankings refreshed for ${source}: ${rows.length} items`);
  }
  console.log('[ingest_fanza] === Ranking update complete ===');
  return { success: written, failure: 0, fetched: written };
}

async function main() {
  const today = new Date();
  const formatDate = (date: Date) => date.toISOString().split('T')[0];

  let lteReleaseDate = formatDate(today);
  let gteReleaseDate: string;

  if (process.env.GTE_RELEASE_DATE) {
    gteReleaseDate = process.env.GTE_RELEASE_DATE;
    console.log(`Using custom gte_release_date: ${gteReleaseDate}`);
  } else {
    const oneYearAgo = new Date();
    oneYearAgo.setFullYear(today.getFullYear() - 1);
    gteReleaseDate = formatDate(oneYearAgo);
  }

  if (process.env.LTE_RELEASE_DATE) {
    lteReleaseDate = process.env.LTE_RELEASE_DATE;
    console.log(`Using custom lte_release_date: ${lteReleaseDate}`);
  }

  console.log(`Fetching videos released between ${gteReleaseDate} and ${lteReleaseDate}...`);

  // ランキング更新モード
  const rankingOnly = process.env.RANKING_ONLY === 'true';
  if (rankingOnly) {
    await auditRun('FANZA', 'ranking', updateRankings);
    return;
  }

  const allSources = [
    { service: 'digital', floor: 'videoa', source: 'FANZA' },
    { service: 'digital', floor: 'videoc', source: 'FANZA_AMATEUR' },
    // アニメは取り込まない（非実写コンテンツ除外）
    // { service: 'digital', floor: 'anime',  source: 'FANZA_ANIME' },
  ];

  // FLOOR env var で特定フロアのみ実行可能（例: FLOOR=videoc）
  const floorFilter = process.env.FLOOR?.trim();
  const sources = floorFilter
    ? allSources.filter((s) => s.floor === floorFilter)
    : allSources;

  if (sources.length === 0) {
    console.error(`[ingest_fanza] No matching sources for FLOOR="${floorFilter}". Available: ${allSources.map((s) => s.floor).join(', ')}`);
    process.exit(1);
  }

  let totalSuccess = 0;
  let totalFailure = 0;
  let totalFetched = 0;

  for (const { service, floor, source } of sources) {
    const result = await auditRun(source, 'ingest', () => ingestSource(service, floor, source, gteReleaseDate, lteReleaseDate));
    totalSuccess += result.success;
    totalFailure += result.failure;
    totalFetched += result.fetched;
  }

  console.log(`[ingest_fanza] all sources completed success=${totalSuccess} failure=${totalFailure} totalFetched=${totalFetched}`);
}

main().catch(() => {
  console.error('[ingest_fanza] run failed');
  process.exitCode = 1;
});

