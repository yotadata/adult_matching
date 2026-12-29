// 作品詳細の関連セクションの組み立て。行き先のページがある区分を足す。仕様: docs/features/related_videos.md
import type { SupabaseClient } from '@supabase/supabase-js';
import { groupRelated, type RelatedVideo } from '@/lib/relatedVideos';
import { SPEC_TAG_NAMES } from '@/lib/specTags';
import { isVrContent } from '@/lib/videoMeta';

// 追加の区分全体の締め切り。関連作品と一緒に表示するので、get_related_videos の打ち切りより延ばさない
const DEADLINE_MS = 2500;
// 女優×ジャンルは作品の多い女優で遅いことがある。ジャンルに切り替える時間を残して打ち切る
const COMBO_TIMEOUT_MS = 1500;
const SIZE = 6;
// 除外と重複で減る分を見込んで多めに取る
const CANDIDATES = 18;
// これより作品の少ないジャンルは、区分が埋まらないので選ばない
const MIN_GENRE_VIDEOS = 12;
// 出演者がこれより多い作品（オムニバス）は、女優×ジャンルを出さない（get_related_videos と同じ）
const MAX_PERFORMERS = 5;

type Named = { id: string; name: string };

export type SectionContext = {
  videoId: string;
  title: string;
  performers: Named[];
  tags: Named[];
  series?: { href: string };
  maker?: { id: string; href: string };
};

export type SectionVideo = Pick<RelatedVideo, 'id' | 'title' | 'thumbnail_url' | 'image_urls' | 'source'>;

export type Section = {
  placement: string;
  title: string;
  videos: SectionVideo[];
  /** 見出しの横の「もっと見る」 */
  moreHref?: string;
  /** 行き先が複数あるときは一覧の下に並べる */
  moreLinks?: { href: string; label: string }[];
};

export type ExtraCandidate = { placement: string; title: string; moreHref: string; videos: SectionVideo[] };

type CandidateRow = SectionVideo & {
  product_url: string | null;
  affiliate_url: string | null;
  delisted_at: string | null;
  video_tags: { tags: Named | null }[];
};

const titleKey = (title: string) => title.normalize('NFKC');

/** 関連作品と追加の区分を並べる。同じ作品は 1 回だけ出し、作品がない区分は省く */
export function buildSections(context: SectionContext, related: RelatedVideo[], extras: ExtraCandidate[]): Section[] {
  const groups = new Map(groupRelated(related).map((g) => [g.key, g]));
  const seenIds = new Set([context.videoId, ...related.map((v) => v.id)]);
  const seenTitles = new Set([context.title, ...related.map((v) => v.title)].map(titleKey));

  const sections: Section[] = [];
  const series = groups.get('series');
  if (series) sections.push({ placement: series.placement, title: series.title, videos: series.videos, moreHref: context.series?.href });

  const performer = groups.get('performer');
  if (performer) {
    const only = context.performers.length === 1 ? context.performers[0] : null;
    sections.push({
      placement: performer.placement,
      title: only ? `${only.name}の出演作` : performer.title,
      videos: performer.videos,
      moreHref: only ? `/performers/${only.id}` : undefined,
      moreLinks: only ? undefined : context.performers.slice(0, MAX_PERFORMERS)
        .map((p) => ({ href: `/performers/${p.id}`, label: `${p.name}の作品をもっと見る` })),
    });
  }

  for (const extra of extras) {
    const videos: SectionVideo[] = [];
    for (const v of extra.videos) {
      if (videos.length === SIZE) break;
      if (seenIds.has(v.id) || seenTitles.has(titleKey(v.title))) continue;
      seenIds.add(v.id);
      seenTitles.add(titleKey(v.title));
      videos.push(v);
    }
    if (videos.length > 0) sections.push({ ...extra, videos });
  }

  const similar = groups.get('similar');
  if (similar) sections.push({ placement: similar.placement, title: similar.title, videos: similar.videos });
  return sections;
}

type Query = (signal: AbortSignal) => PromiseLike<{ data: unknown; error: { code?: string } | null }>;

/** 失敗や時間切れは null にして、その区分だけを出さない */
async function attempt<T>(label: string, signal: AbortSignal, run: Query): Promise<T | null> {
  try {
    const { data, error } = await run(signal);
    if (!error) return data as T;
    console.warn(`video section failed: ${label} (${error.code})`);
  } catch {
    console.warn(`video section failed: ${label}`);
  }
  return null;
}

type Source = { placement: string; title: string; moreHref: string; ids: string[] };

/** 女優×ジャンル（なければジャンル）と、同じメーカーの候補。表示順に返す */
export async function getExtraSections(client: SupabaseClient, context: SectionContext): Promise<ExtraCandidate[]> {
  const tags = context.tags.filter((t) => !SPEC_TAG_NAMES.has(t.name) && !isVrContent([t]));
  const tagIds = tags.map((t) => t.id);
  const performers = context.performers.length <= MAX_PERFORMERS ? context.performers : [];
  const deadline = AbortSignal.timeout(DEADLINE_MS);

  const makerSource = async (): Promise<Source | null> => {
    const maker = context.maker;
    if (!maker) return null;
    const rows = await attempt<{ video_id: string }[]>('maker', deadline, (signal) => client
      .from('catalog_video_order').select('video_id').eq('entity_id', maker.id)
      .order('released_at', { ascending: false }).order('video_id', { ascending: false })
      .limit(CANDIDATES).abortSignal(signal));
    return rows && { placement: 'related_maker', title: '同じメーカーの作品', moreHref: maker.href, ids: rows.map((r) => r.video_id) };
  };

  const genreSource = async (): Promise<Source | null> => {
    if (tagIds.length === 0) return null;
    const [totals, combos] = await Promise.all([
      attempt<{ tag_id: string; video_count: number }[]>('totals', deadline, (signal) => client
        .from('tag_video_totals').select('tag_id, video_count').in('tag_id', tagIds).abortSignal(signal)),
      performers.length === 0 ? null : attempt<{ performer_id: string; tag_id: string }[]>('combos', deadline, (signal) => client
        .from('performer_tag_index').select('performer_id, tag_id')
        .in('performer_id', performers.map((p) => p.id)).in('tag_id', tagIds).abortSignal(signal)),
    ]);
    if (!totals) return null;
    // その作品らしさが出るように、全体の作品数が少ないジャンルから選ぶ
    const count = new Map(totals.map((t) => [t.tag_id, Number(t.video_count)]));
    const byRarity = (a: string, b: string) => (count.get(a) ?? Infinity) - (count.get(b) ?? Infinity) || a.localeCompare(b);
    const nameOf = (id: string) => tags.find((t) => t.id === id)!.name;

    const combo = [...(combos ?? [])].sort((a, b) => byRarity(a.tag_id, b.tag_id) || a.performer_id.localeCompare(b.performer_id))[0];
    if (combo) {
      const data = await attempt<{ video_ids: string[] }>('performer tag', AbortSignal.any([deadline, AbortSignal.timeout(COMBO_TIMEOUT_MS)]), (signal) => client
        .rpc('get_performer_tag_page', { p_performer_id: combo.performer_id, p_tag_id: combo.tag_id, p_offset: 0, p_limit: CANDIDATES })
        .abortSignal(signal));
      // 取れなければ、下のジャンルの区分に切り替える
      if (data) {
        const performer = performers.find((p) => p.id === combo.performer_id)!;
        return {
          placement: 'related_performer_tag',
          title: `${performer.name}の「${nameOf(combo.tag_id)}」作品`,
          moreHref: `/performers/${combo.performer_id}/tags/${combo.tag_id}`,
          ids: data.video_ids,
        };
      }
    }

    const genre = tagIds.filter((id) => (count.get(id) ?? 0) >= MIN_GENRE_VIDEOS).sort(byRarity)[0];
    if (!genre) return null;
    const rows = await attempt<{ video_id: string }[]>('genre', deadline, (signal) => client
      .from('tag_video_order').select('video_id').eq('tag_id', genre)
      .order('released_at', { ascending: false }).order('video_id', { ascending: false })
      .limit(CANDIDATES).abortSignal(signal));
    return rows && { placement: 'related_genre', title: `「${nameOf(genre)}」の作品`, moreHref: `/tags/${genre}`, ids: rows.map((r) => r.video_id) };
  };

  const [genre, maker] = await Promise.all([genreSource(), makerSource()]);
  // 女優×ジャンル、メーカー、ジャンルの順
  const sources = (genre?.placement === 'related_genre' ? [maker, genre] : [genre, maker]).filter((s): s is Source => s !== null);
  const ids = [...new Set(sources.flatMap((s) => s.ids))];
  if (ids.length === 0) return [];

  const rows = await attempt<CandidateRow[]>('videos', deadline, (signal) => client
    .from('videos')
    .select('id, title, thumbnail_url, image_urls, source, product_url, affiliate_url, delisted_at, video_tags(tags(id, name))')
    .in('id', ids).abortSignal(signal));
  if (!rows) return [];
  // 関連作品と同じ除外: 配信終了、VR、FANZA_ANIME、サムネイルか購入リンクがないもの
  const usable = new Map(rows
    .filter((v) => !v.delisted_at && v.source !== 'FANZA_ANIME' && v.thumbnail_url && (v.affiliate_url ?? v.product_url)
      && !isVrContent(v.video_tags.flatMap((r) => (r.tags ? [r.tags] : []))))
    .map((v) => [v.id, { id: v.id, title: v.title, thumbnail_url: v.thumbnail_url, image_urls: v.image_urls, source: v.source }]));

  return sources.map(({ ids: sourceIds, ...section }) => ({
    ...section,
    videos: sourceIds.flatMap((id) => usable.get(id) ?? []),
  }));
}
