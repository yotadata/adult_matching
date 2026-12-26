import axios from 'axios';
import { createClient } from '@supabase/supabase-js';
import ws from 'ws';
import * as dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';
import { auditRun, syncLinkedFlag } from '../data_quality/ingestion.ts';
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
const debugLogs = process.env.INGEST_FANZA_DEBUG === '1';

type RawActress = string | { id?: string | null; name?: string | null; ruby?: string | null };

type VideoInsertPayload = {
  external_id: string;
  title: string;
  description: string | null;
  thumbnail_url: string | null;
  thumbnail_vertical_url: string | null;
  preview_video_url: string | null;
  sample_video_url: string | null;
  product_released_at: string | null;
  duration_seconds: number | null;
  director: string | null;
  series: string | null;
  maker: string | null;
  label: string | null;
  product_url: string | null;
  affiliate_url: string | null;
  price: number | null;
  image_urls: string[] | null;
  distribution_code: string | null;
  maker_code: string | null;
  source: string;
};

type PreparedVideoData = VideoInsertPayload & {
  genres: string[];
  actresses: RawActress[];
};

const tagCache = new Map<string, string>();
const tagGroupIdCache = new Map<string, string>();
const performerNameCache = new Map<string, string>();
const performerFanzaCache = new Map<string, string>();
const DEFAULT_TAG_GROUP_NAME = '未分類';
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

function toFanzaAffiliate(rawUrl: string | null | undefined, affiliateId: string | undefined | null): string | null {
  if (!rawUrl) return null;
  if (rawUrl.startsWith('https://al.fanza.co.jp/')) return rawUrl;
  if (!affiliateId) return rawUrl;
  const lurl = encodeURIComponent(rawUrl);
  const aid = encodeURIComponent(affiliateId);
  return `https://al.fanza.co.jp/?lurl=${lurl}&af_id=${aid}&ch=link_tool&ch_id=link`;
}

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

function coalesce<T>(...vals: (T | undefined | null)[]): T | null {
  for (const v of vals) if (v != null) return v as T;
  return null;
}

function parseDurationSeconds(raw: string | number | null | undefined): number | null {
  if (raw == null) return null;
  // HH:MM:SS または MM:SS 形式 (videoc)
  if (typeof raw === 'string' && raw.includes(':')) {
    const parts = raw.split(':').map(Number);
    if (parts.some(isNaN)) return null;
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    return null;
  }
  // 数値（分）形式 (videoa)
  if (typeof raw === 'number') return raw > 0 ? raw * 60 : null;
  // 文字列の数値（分）
  const asNum = Number(raw);
  if (!isNaN(asNum) && asNum > 0) return asNum * 60;
  // "X分" 形式
  const minMatch = String(raw).match(/(\d+)\s*分/);
  if (minMatch) return parseInt(minMatch[1], 10) * 60;
  return null;
}

function normalizeFanzaDateTime(input: string | undefined | null): string | null {
  if (!input) return null;
  const raw = input.trim();
  if (!raw) return null;
  if (/^\d{8}$/.test(raw)) {
    return `${raw.slice(0, 4)}-${raw.slice(4, 6)}-${raw.slice(6, 8)}T00:00:00`;
  }
  if (/^\d{4}-\d{2}-\d{2}$/.test(raw)) return `${raw}T00:00:00`;
  if (/^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(:\d{2})?$/.test(raw)) {
    const [datePart, timePart] = raw.replace(/\s+/, ' ').split(' ');
    const time = timePart.length === 5 ? `${timePart}:00` : timePart;
    return `${datePart}T${time}`;
  }
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$/.test(raw)) {
    return raw.length === 16 ? `${raw}:00` : raw;
  }
  return raw;
}

function pickName(value: any): string | null {
  if (!value) return null;
  if (Array.isArray(value)) {
    const names = value.map((v) => (typeof v === 'string' ? v : v?.name)).filter(Boolean);
    return names.length ? names.join(' / ') : null;
  }
  return typeof value === 'string' ? value : value?.name ?? null;
}

function unique<T>(array: (T | null | undefined)[]): T[] {
  return Array.from(new Set(array.filter((item): item is T => Boolean(item))));
}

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

async function ensureTagId(name: string): Promise<string | null> {
  if (!name) return null;
  if (tagCache.has(name)) return tagCache.get(name) ?? null;

  const { data, error } = await supabase
    .from('tags')
    .upsert([{ name }], { onConflict: 'name' })
    .select('id, tag_group_id, name')
    .single();

  if (error || !data) {
    throw new Error('Tag upsert failed');
  }

  tagCache.set(name, data.id);
  await ensureTagGroupAssignment(data.id, data.name ?? name, data.tag_group_id);
  return data.id;
}

async function ensureTagGroupAssignment(tagId: string, tagName: string, currentGroupId: string | null) {
  if (currentGroupId) return;
  const preferredGroupName = csvTagGroupMap.get(tagName) ?? DEFAULT_TAG_GROUP_NAME;
  const targetGroupId = await getTagGroupIdByName(preferredGroupName);
  if (!targetGroupId) return;

  const { error } = await supabase
    .from('tags')
    .update({ tag_group_id: targetGroupId })
    .eq('id', tagId)
    .is('tag_group_id', null);

  if (error) throw new Error('Tag group update failed');
}

async function getTagGroupIdByName(name: string): Promise<string | null> {
  if (tagGroupIdCache.has(name)) return tagGroupIdCache.get(name) ?? null;

  const { data, error } = await supabase
    .from('tag_groups')
    .select('id')
    .eq('name', name)
    .maybeSingle();

  if (error) {
    throw new Error('Tag group lookup failed');
  }

  if (!data) {
    tagGroupIdCache.set(name, '');
    return null;
  }

  tagGroupIdCache.set(name, data.id);
  return data.id;
}

async function ensurePerformerId(name: string | null, fanzaId: string | null, ruby: string | null): Promise<string | null> {
  const normalizedName = name?.trim() ?? null;

  if (fanzaId && performerFanzaCache.has(fanzaId)) return performerFanzaCache.get(fanzaId) ?? null;
  if (!fanzaId && normalizedName && performerNameCache.has(normalizedName)) return performerNameCache.get(normalizedName) ?? null;

  if (fanzaId) {
    const { data: existingByFanza, error: fanzaLookupError } = await supabase
      .from('performers')
      .select('id, name, fanza_actress_id')
      .eq('fanza_actress_id', fanzaId)
      .maybeSingle();
    if (fanzaLookupError) throw new Error('Performer lookup failed');
    if (existingByFanza) {
      const performerId = existingByFanza.id;
      if (existingByFanza.fanza_actress_id) performerFanzaCache.set(existingByFanza.fanza_actress_id, performerId);
      const n = existingByFanza.name?.trim();
      if (n) performerNameCache.set(n, performerId);
      return performerId;
    }
  }

  if (!fanzaId && normalizedName) {
    const { data: existingByName, error: nameLookupError } = await supabase
      .from('performers')
      .select('id, name, fanza_actress_id')
      .eq('name', normalizedName)
      .maybeSingle();
    if (nameLookupError) throw new Error('Performer lookup failed');
    if (existingByName) {
      const performerId = existingByName.id;
      performerNameCache.set(normalizedName, performerId);
      const f = existingByName.fanza_actress_id?.trim();
      if (f) performerFanzaCache.set(f, performerId);
      return performerId;
    }
  }

  if (!normalizedName && !fanzaId) return null;

  const upsertPayload = fanzaId
    ? { name: normalizedName ?? fanzaId, fanza_actress_id: fanzaId, ...(ruby ? { ruby } : {}) }
    : { name: normalizedName };

  const { data: upserted, error: upsertError } = await supabase
    .from('performers')
    .upsert([upsertPayload], { onConflict: fanzaId ? 'fanza_actress_id' : 'name' })
    .select('id, name, fanza_actress_id')
    .single();

  if (upsertError || !upserted) {
    throw new Error('Performer upsert failed');
  }

  const performerId = upserted.id;
  const returnedName = upserted.name?.trim() ?? normalizedName;
  if (returnedName) performerNameCache.set(returnedName, performerId);
  const returnedFanza = upserted.fanza_actress_id ?? fanzaId;
  if (returnedFanza) performerFanzaCache.set(returnedFanza, performerId);
  if (normalizedName) performerNameCache.set(normalizedName, performerId);
  if (fanzaId) performerFanzaCache.set(fanzaId, performerId);

  return performerId;
}

async function insertVideoData(data: PreparedVideoData): Promise<boolean> {
  const videoPayload: VideoInsertPayload = {
    external_id: data.external_id,
    title: data.title,
    description: data.description ?? null,
    thumbnail_url: data.thumbnail_url ?? null,
    thumbnail_vertical_url: data.thumbnail_vertical_url ?? null,
    preview_video_url: data.preview_video_url ?? null,
    sample_video_url: data.sample_video_url ?? null,
    product_released_at: data.product_released_at ?? null,
    duration_seconds: data.duration_seconds ?? null,
    director: data.director ?? null,
    series: data.series ?? null,
    maker: data.maker ?? null,
    label: data.label ?? null,
    product_url: data.product_url ?? null,
    affiliate_url: data.affiliate_url ?? null,
    price: data.price ?? null,
    image_urls: data.image_urls ?? null,
    distribution_code: data.distribution_code ?? null,
    maker_code: data.maker_code ?? null,
    source: data.source,
  };

  const { data: upsertedVideo, error: videoError } = await supabase
    .from('videos')
    .upsert([videoPayload], { onConflict: 'external_id' })
    .select('id')
    .single();

  if (videoError || !upsertedVideo) {
    console.error(`[ingest_fanza] video upsert failed external_id=${data.external_id}:`, videoError);
    return false;
  }

  const videoId = upsertedVideo.id;

  const uniqueGenres = unique<string>(data.genres ?? []);
  const tagRows: { video_id: string; tag_id: string }[] = [];
  for (const genreName of uniqueGenres) {
    const tagId = await ensureTagId(genreName);
    if (!tagId) return false;
    tagRows.push({ video_id: videoId, tag_id: tagId });
  }

  if (tagRows.length) {
    const { error: videoTagError } = await supabase
      .from('video_tags')
      .upsert(tagRows, { onConflict: 'video_id,tag_id' });
    if (videoTagError) {
      console.error('[ingest_fanza] video_tags upsert failed');
      return false;
    }
  }

  const performerRows: { video_id: string; performer_id: string }[] = [];
  for (const actress of data.actresses ?? []) {
    const name = typeof actress === 'string' ? actress : actress?.name ?? null;
    const fanzaId = typeof actress === 'object' ? actress?.id ?? null : null;
    const ruby = typeof actress === 'object' ? actress?.ruby ?? null : null;
    const performerId = await ensurePerformerId(name, fanzaId, ruby);
    if (!performerId) return false;
    performerRows.push({ video_id: videoId, performer_id: performerId });
  }

  if (performerRows.length) {
    const distinctRows = new Map<string, { video_id: string; performer_id: string }>();
    for (const row of performerRows) {
      const key = `${row.video_id}:${row.performer_id}`;
      if (!distinctRows.has(key)) distinctRows.set(key, row);
    }
    const { error: videoPerformerError } = await supabase
      .from('video_performers')
      .upsert(Array.from(distinctRows.values()), { onConflict: 'video_id,performer_id' });
    if (videoPerformerError) {
      console.error('[ingest_fanza] video_performers upsert failed');
      return false;
    }
  }

  if (!(await syncLinkedFlag(supabase, videoId))) {
    console.error('[ingest_fanza] has_performer sync failed');
    return false;
  }
  return true;
}

async function ingestSource(
  service: string,
  floor: string,
  source: string,
  gteReleaseDate: string,
  lteReleaseDate: string,
): Promise<{ success: number; failure: number; fetched: number }> {
  console.log(`\n[ingest_fanza] === Starting source: ${source} (${service}/${floor}) ===`);
  let offset = 1;
  const hits = 100;
  let totalCount = 0;
  let fetchedCount = 0;
  let successCount = 0;
  let failureCount = 0;

  while (true) {
    const apiGteDate = normalizeApiDate(gteReleaseDate, 'start');
    const apiLteDate = normalizeApiDate(lteReleaseDate, 'end');
    const query: Record<string, any> = { hits, offset, sort: '-date' };
    if (apiGteDate) query.gte_date = apiGteDate;
    if (apiLteDate) query.lte_date = apiLteDate;

    const result = await fetchFanzaApiItems(query, service, floor);

    if (result.items.length === 0) {
      if (fetchedCount < Math.max(totalCount, Number(result.total_count))) throw new Error('Unexpected empty API page');
      break;
    }

    if (totalCount === 0) {
      totalCount = result.total_count;
      console.log(`[ingest_fanza] Total items found: ${totalCount}`);
    }

    for (const item of result.items) {
      // volume は root level (item.volume) にある。videoa は分数の数値、videoc は HH:MM:SS 形式
      const durationSeconds: number | null = parseDurationSeconds(item.volume ?? item.iteminfo?.volume ?? null);

      let parsedPrice: number | null = null;
      if (item.prices && item.prices.price != null) {
        const priceString = String(item.prices.price).replace(/[^0-9.]/g, '');
        const n = parseFloat(priceString);
        parsedPrice = isNaN(n) ? null : n;
        if (debugLogs) {
          console.log(`[ingest_fanza] price parsed external_id=${item.content_id} raw="${item.prices.price}" parsed=${parsedPrice}`);
        }
      }

      const sm = item.sampleMovieURL ?? {};
      const previewUrl: string | null = coalesce(
        sm.size_720_480,
        sm.size_644_414,
        sm.size_560_360,
        sm.size_476_306
      );

      let imageUrls: string[] | null = coalesce(
        item.sampleImageURL?.sample_l?.image,
        item.sampleImageURL?.sample_s?.image
      );
      // FANZA_AMATEUR は sampleImageURL が返らないケースがある。
      // thumbnail_url から js-001〜js-005 を生成してフォールバックとする。
      if (!imageUrls && source === 'FANZA_AMATEUR' && item.imageURL?.list) {
        const base = (item.imageURL.list as string).replace(/jm\.jpg$/, '');
        imageUrls = [1, 2, 3, 4, 5].map((n) => `${base}js-${String(n).padStart(3, '0')}.jpg`);
      }
      const horizontalThumbnail: string | null = coalesce(
        item.imageURL?.large,
        item.imageURL?.list,
        item.imageURL?.small
      );
      const verticalThumbnail: string | null = coalesce(
        item.imageURL?.small,
        item.imageURL?.large,
        item.imageURL?.list
      );

      const genres = item.iteminfo?.genre
        ? (Array.isArray(item.iteminfo.genre)
            ? item.iteminfo.genre.map((g: any) => g.name).filter(Boolean)
            : [item.iteminfo.genre.name])
        : [];
      const actressesRaw: RawActress[] = item.iteminfo?.actress
        ? (Array.isArray(item.iteminfo.actress) ? item.iteminfo.actress : [item.iteminfo.actress])
        : [];

      const videoData: PreparedVideoData = {
        external_id: item.content_id,
        title: item.title,
        description: null,
        thumbnail_url: horizontalThumbnail,
        thumbnail_vertical_url: verticalThumbnail,
        preview_video_url: previewUrl,
        sample_video_url: previewUrl,
        product_released_at: normalizeFanzaDateTime(item.date) ?? null,
        duration_seconds: durationSeconds,
        director: pickName(item.iteminfo?.director),
        series: pickName(item.iteminfo?.series),
        maker: pickName(item.iteminfo?.maker),
        label: pickName(item.iteminfo?.label),
        genres,
        actresses: actressesRaw,
        product_url: item.URL ?? null,
        affiliate_url: item.affiliateURL ?? toFanzaAffiliate(item.URL, fanzaLinkAffiliateId),
        price: parsedPrice,
        image_urls: imageUrls,
        distribution_code: (item as any).jancode ?? null,
        maker_code: (item as any).maker_product ?? item.product_id ?? null,
        source,
      };

      const upserted = await insertVideoData(videoData);
      if (upserted) successCount++; else {
        failureCount++;
        if(guarded) throw new Error('Ingestion stopped after failed database write');
      }
      fetchedCount++;
    }

    console.log(`[ingest_fanza] fetched ${fetchedCount} / ${totalCount}`);

    if (fetchedCount >= totalCount) break;
    if (offset + hits > 50000) {
      console.log('[ingest_fanza] Offset limit (50000) reached. Stopping pagination.');
      break;
    }
    offset += hits;
  }

  return { success: successCount, failure: failureCount + Number(fetchedCount < totalCount), fetched: fetchedCount };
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
    // 対象ソースを全削除してから挿入（圏外落ちを自動的に除去）
    const { error: delError } = await supabase
      .from('fanza_rankings')
      .delete()
      .eq('source', source);
    if (delError) {
      throw new Error('Ranking delete failed');
    }

    if (rows.length > 0) {
      const { error: insError } = await supabase.from('fanza_rankings').insert(rows);
      if (insError) {
        throw new Error('Ranking insert failed');
      }
    }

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

