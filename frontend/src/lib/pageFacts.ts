// 作品・女優・ジャンルのページに出す紹介の文。DB にある事実だけを並べる。仕様: docs/features/page_facts.md
import type { SupabaseClient } from '@supabase/supabase-js';
import { SPEC_TAG_NAMES } from '@/lib/specTags';

const DEADLINE_MS = 2500;
// 出演者ごとに 2 回数えるので、人数を絞る
const MAX_PERFORMERS = 3;
const MAX_GENRES = 5;

type Named = { id: string; name: string };
/** total は当サイトの収録本数。position は発売日の古い順で何本目か（分からなければ null） */
export type Standing = { total: number; position: number | null };

const format = (value: string, options: Intl.DateTimeFormatOptions) =>
  new Intl.DateTimeFormat('ja-JP', { timeZone: 'Asia/Tokyo', ...options }).format(new Date(value));
const month = (value: string) => format(value, { year: 'numeric', month: 'long' });
const count = (n: number) => n.toLocaleString('ja-JP');
const minutesOf = (seconds: number | null) => (seconds ? Math.round(seconds / 60) : 0);
export const durationLabel = (seconds: number | null) => (minutesOf(seconds) > 0 ? `${minutesOf(seconds)}分` : null);

export type VideoFactsInput = {
  performers: (Named & { standing: Standing | null })[];
  performerCount: number;
  maker: string | null;
  releasedAt: string | null;
  durationSeconds: number | null;
  genres: string[];
  series: { name: string; standing: Standing } | null;
  makerTotal: number | null;
};

export function videoFacts(input: VideoFactsInput, now = Date.now()): string[] {
  const facts: string[] = [];
  const names = input.performers.map((p) => p.name).join('、');
  const who = names ? `${names}${input.performerCount > input.performers.length ? 'ほか' : ''}が出演する` : '';
  const maker = input.maker?.replace(/^-+$/, '') ?? '';
  const subject = `${who}${maker ? `${maker}の` : ''}作品`;
  if (input.releasedAt) {
    const upcoming = new Date(input.releasedAt).getTime() > now;
    const date = format(input.releasedAt, { year: 'numeric', month: 'long', day: 'numeric' });
    facts.push(`${subject}で、${date}${upcoming ? 'に発売予定です' : 'に発売されました'}。`);
  } else if (who || maker) {
    facts.push(`${subject}です。`);
  }
  const duration = durationLabel(input.durationSeconds);
  if (duration) facts.push(`収録時間は${duration}です。`);
  if (input.genres.length > 0) facts.push(`ジャンルは${input.genres.slice(0, MAX_GENRES).map((g) => `「${g}」`).join('')}などです。`);
  for (const p of input.performers) {
    if (!p.standing) continue;
    const { total, position } = p.standing;
    if (total === 1) facts.push(`当サイトに収録している${p.name}の出演作は、この作品だけです。`);
    else facts.push(`当サイトには${p.name}の出演作が${count(total)}本あります${position ? `。この作品は発売日の古い順で${count(position)}本目です` : ''}。`);
  }
  if (input.series && input.series.standing.total > 1) {
    const { total, position } = input.series.standing;
    facts.push(`シリーズ「${input.series.name}」は${count(total)}本を収録していて${position ? `、この作品は${count(position)}本目です` : 'います'}。`);
  }
  if (input.makerTotal && maker) facts.push(`${maker}の作品は、当サイトに${count(input.makerTotal)}本あります。`);
  return facts;
}

export type VideoFactsContext = {
  videoId: string;
  performers: Named[];
  tags: Named[];
  maker: string | null;
  releasedAt: string | null;
  durationSeconds: number | null;
  delisted: boolean;
  seriesLink?: Named;
  makerLink?: Named;
};

/** 本数の取得に失敗しても、その文を省くだけにする */
export async function getVideoFacts(client: SupabaseClient, context: VideoFactsContext): Promise<string[]> {
  const signal = AbortSignal.timeout(DEADLINE_MS);

  const standing = async (table: string, column: string, id: string): Promise<Standing | null> => {
    // 配信終了の作品は並びの表にないので、何本目かは出せない
    if (context.delisted) return null;
    const base = () => client.from(table).select('video_id', { count: 'exact', head: true }).eq(column, id);
    const at = context.releasedAt && new Date(context.releasedAt).toISOString();
    try {
      const [all, older, sameDate, undated] = await Promise.all([
        base().abortSignal(signal),
        at ? base().lt('released_at', at).abortSignal(signal) : null,
        at ? base().eq('released_at', at).abortSignal(signal) : null,
        at ? base().eq('released_at', '-infinity').abortSignal(signal) : null,
      ]);
      if (all.error || !all.count) return null;
      // 発売日のない作品や、同じ日の作品があると順番が決まらないので、何本目かは出さない
      const ordered = older && !older.error && sameDate?.count === 1 && !undated?.error && undated?.count === 0;
      return { total: all.count, position: ordered ? (older.count ?? 0) + 1 : null };
    } catch {
      return null;
    }
  };

  const makerTotal = async (): Promise<number | null> => {
    if (!context.makerLink) return null;
    try {
      const { data, error } = await client.from('catalog_stats').select('video_count')
        .eq('entity_id', context.makerLink.id).abortSignal(signal).maybeSingle();
      return error || !data ? null : Number(data.video_count);
    } catch {
      return null;
    }
  };

  const [performers, series, total] = await Promise.all([
    Promise.all(context.performers.slice(0, MAX_PERFORMERS)
      .map(async (p) => ({ ...p, standing: await standing('performer_video_order', 'performer_id', p.id) }))),
    context.seriesLink ? standing('catalog_video_order', 'entity_id', context.seriesLink.id) : null,
    makerTotal(),
  ]);

  return videoFacts({
    performers,
    performerCount: context.performers.length,
    maker: context.maker,
    releasedAt: context.releasedAt,
    durationSeconds: context.durationSeconds,
    genres: context.tags.filter((t) => !SPEC_TAG_NAMES.has(t.name)).map((t) => t.name),
    series: context.seriesLink && series ? { name: context.seriesLink.name, standing: series } : null,
    makerTotal: total,
  });
}

export function performerFacts(input: {
  name: string;
  total: number;
  firstReleasedAt?: string | null;
  latestReleasedAt?: string | null;
  genres: { name: string; video_count: number }[];
  costars: string[];
}): string[] {
  const { name, total, firstReleasedAt: first, latestReleasedAt: latest } = input;
  const facts = [`当サイトに収録している${name}の出演作は${count(total)}本です。`];
  if (first && latest) {
    facts.push(month(first) === month(latest) ? `発売時期は${month(first)}です。` : `発売時期は${month(first)}から${month(latest)}までです。`);
  }
  const genres = input.genres.slice(0, MAX_GENRES);
  if (genres.length > 0) {
    facts.push(total === 1
      ? `ジャンルは${genres.map((g) => `「${g.name}」`).join('')}などです。`
      : `出演作に多いジャンルは${genres.map((g) => `「${g.name}」（${count(g.video_count)}本）`).join('、')}です。`);
  }
  if (input.costars.length > 0) facts.push(`共演した女優には${input.costars.slice(0, 3).join('、')}がいます。`);
  return facts;
}

export type Work = {
  id: string;
  title: string;
  maker: string | null;
  series: string | null;
  duration_seconds: number | null;
  product_released_at: string | null;
};

/** 作品が少ない女優のページで、1 本ごとの情報を並べる */
export function workSummary(work: Work): string {
  const value = (v: string | null) => (v && !/^-+$/.test(v) ? v : null);
  return [
    work.product_released_at && `${month(work.product_released_at)}発売`,
    durationLabel(work.duration_seconds) && `収録${durationLabel(work.duration_seconds)}`,
    value(work.maker) && `メーカー: ${work.maker}`,
    value(work.series) && `シリーズ: ${work.series}`,
  ].filter(Boolean).join('、');
}
