import { unstable_cache } from 'next/cache';
import { SPEC_TAG_NAMES } from '@/lib/specTags';
import { supabase } from '@/lib/supabase';
import { PAGE_SIZE, type ListedVideo } from '@/lib/videoListing';

// メーカー・シリーズのページ。RLS で公開中の対象だけが読める。仕様: docs/features/catalog_pages.md
// 名前が「シリーズ」で終わるときは重ねない
const asSeries = (name: string) => (name.endsWith('シリーズ') ? name : `${name}シリーズ`);

export const CATALOG = {
  maker: { path: '/makers', label: 'メーカー', heading: (name: string) => `${name}の作品一覧`, title: (name: string, n: string) => `${name}のAV作品一覧（${n}作品）` },
  series: { path: '/series', label: 'シリーズ', heading: (name: string) => `${asSeries(name)}の作品一覧`, title: (name: string, n: string) => `${asSeries(name)} 作品一覧（${n}作品）` },
} as const;

export type CatalogKind = keyof typeof CATALOG;
export type Related = { id: string; name: string; count: number };
export type CatalogEntry = {
  id: string;
  name: string;
  key: string;
  makerKey: string;
  total: number;
  firstReleased: string | null;
  latestReleased: string | null;
  bySource: Record<string, number>;
  topPerformers: Related[];
  topTags: Related[];
  refreshedAt: string;
};

type Stats = {
  video_count: number; first_released: string | null; latest_released: string | null;
  by_source: Record<string, number>; top_performers: Related[]; top_tags: Related[]; refreshed_at: string;
};
type Row = { id: string; name: string; key: string; maker_key: string; catalog_stats: Stats | null };

const SELECT = 'id, name, key, maker_key, catalog_stats(video_count, first_released, latest_released, by_source, top_performers, top_tags, refreshed_at)';

function toEntry(row: Row): CatalogEntry | null {
  const s = row.catalog_stats;
  if (!s || s.video_count < 1) return null;
  return {
    id: row.id, name: row.name, key: row.key, makerKey: row.maker_key, total: Number(s.video_count),
    firstReleased: s.first_released, latestReleased: s.latest_released, bySource: s.by_source,
    topPerformers: s.top_performers, topTags: s.top_tags, refreshedAt: s.refreshed_at,
  };
}

// 失敗は例外にする（空や 404 にすると、ページが検索結果から消える）
export async function getCatalogEntry(kind: CatalogKind, id: string): Promise<CatalogEntry | null> {
  const { data, error } = await supabase.from('catalog_entities').select(SELECT).eq('kind', kind).eq('id', id).eq('status', 'published').maybeSingle();
  if (error?.code === '22P02') return null;
  if (error) throw new Error(`catalog_entities query failed: ${error.message}`);
  if (!data) return null;
  const entry = toEntry(data as unknown as Row);
  // 公開中なのに集計がないのは不整合
  if (!entry) throw new Error('published catalog entry has no stats');
  return entry;
}

export type CatalogCover = { source: string; thumbnail_url: string | null; image_urls: string[] | null };
// makerKey 以下はシリーズの一覧で使う。makerId はメーカーのページがあるときだけ
export type CatalogListItem = {
  id: string; name: string; total: number; cover: CatalogCover | null;
  makerKey: string; makerId: string | null; makerName: string | null; genres: string[];
  popularity: number;
};

// シリーズのジャンルは、収録作品の半分以上に付くタグ（画質や配信形態を除く）
const genresOf = (tags: Related[], total: number) => tags.filter((t) => t.count * 2 >= total && !SPEC_TAG_NAMES.has(t.name)).map((t) => t.name);

// ブラウザに渡すので、画像の URL は表示に使う分だけにする
const toCover = (v: CatalogCover): CatalogCover => ({
  source: v.source, thumbnail_url: v.thumbnail_url,
  image_urls: v.source === 'FANZA_AMATEUR' ? v.image_urls?.slice(0, 1) ?? null : null,
});

// 一覧は問い合わせが多く、中身は 1 日に数回しか変わらないので、保存して使い回す。
// 期限が切れた直後のアクセスには前の値を返し、裏で読み直す。失敗した結果は保存されない
const CACHE_SECONDS = 3600;
// デプロイをまたいで保存が残るので、形の違う古い値を読まないように分ける
const CACHE_VERSION = process.env.VERCEL_GIT_COMMIT_SHA ?? '';
const cachedList = unstable_cache(loadCatalogList, ['catalog-list', CACHE_VERSION], { revalidate: CACHE_SECONDS });
const cachedPopularity = unstable_cache(loadPopularity, ['series-popularity', CACHE_VERSION], { revalidate: CACHE_SECONDS });

export async function getCatalogList(kind: CatalogKind): Promise<CatalogListItem[]> {
  // 順位が取れなくても、作品数の順で一覧は出す
  const [items, scores] = await Promise.all([
    cachedList(kind),
    kind === 'series' ? cachedPopularity().catch((e: Error & { partial?: [string, number][] }) => {
      console.error(e.message);
      // 取れた分の順位は表示に使う（保存はしない）
      return e.partial ?? [];
    }) : [],
  ]);
  const byId = new Map(scores);
  return items.map((i) => ({ ...i, popularity: byId.get(i.id) ?? 0 }))
    .sort((a, b) => b.popularity - a.popularity || b.total - a.total || a.id.localeCompare(b.id));
}

// 1 回の問い合わせで返る行数には上限があるので、分けて全件を読む
async function loadCatalogList(kind: CatalogKind): Promise<CatalogListItem[]> {
  const SIZE = 1000;
  const items: CatalogListItem[] = [];
  for (let from = 0; ; from += SIZE) {
    const { data, error } = await supabase.from('catalog_entities').select('id, name, maker_key, catalog_stats(video_count, top_tags, videos(source, thumbnail_url, image_urls, delisted_at, maker))')
      .eq('kind', kind).eq('status', 'published').order('id').range(from, from + SIZE - 1);
    if (error) throw new Error(`catalog_entities query failed: ${error.message}`);
    const rows = data as unknown as {
      id: string; name: string; maker_key: string;
      catalog_stats: { video_count: number; top_tags: Related[]; videos: (CatalogCover & { delisted_at: string | null; maker: string | null }) | null } | null;
    }[];
    for (const r of rows) {
      if (!r.catalog_stats) continue;
      // 集計の後に配信終了した作品の画像は出さない
      const video = r.catalog_stats.videos;
      const total = Number(r.catalog_stats.video_count);
      items.push({ id: r.id, name: r.name, total, cover: video && !video.delisted_at ? toCover(video) : null,
        makerKey: r.maker_key, makerId: null, makerName: kind === 'series' ? video?.maker ?? null : null,
        genres: kind === 'series' ? genresOf(r.catalog_stats.top_tags, total) : [], popularity: 0 });
    }
    if (rows.length < SIZE) break;
  }
  if (kind === 'series') await addMakerNames(items);
  return items;
}

// 人気は、収録作品の FANZA ランキングの順位から出す（上位の作品が多いほど大きい）。
// ランキングに作品がないシリーズは 0 で、作品数の多い順（定番）に並ぶ。
// サイトのいいねは件数が少ないので使わない
async function loadPopularity(): Promise<[string, number][]> {
  // 1 回で返るのは 1,000 行まで。使う 2 つのランキング（各 500 位）に絞る
  const ranking = await supabase.from('fanza_rankings').select('video_id, rank')
    .in('source', ['fanza_videoa', 'fanza_videoc']).not('video_id', 'is', null);
  if (ranking.error) throw new Error(`Failed to load rankings (${ranking.error.code})`);
  const best = new Map<string, number>();
  for (const r of ranking.data as { video_id: string | null; rank: number }[]) {
    if (r.video_id) best.set(r.video_id, Math.min(r.rank, best.get(r.video_id) ?? r.rank));
  }

  const scores = new Map<string, number>();
  let failure: string | undefined;
  const ids = [...best.keys()];
  const SIZE = 100;
  const chunks = Array.from({ length: Math.ceil(ids.length / SIZE) }, (_, i) => ids.slice(i * SIZE, (i + 1) * SIZE));
  await Promise.all(chunks.map(async (chunk) => {
    const { data, error } = await supabase.from('catalog_video_order').select('entity_id, video_id').in('video_id', chunk);
    if (error) {
      failure = `Failed to load ranked works (${error.code})`;
      return;
    }
    for (const r of data as { entity_id: string; video_id: string }[]) {
      scores.set(r.entity_id, (scores.get(r.entity_id) ?? 0) + Math.max(501 - best.get(r.video_id)!, 1));
    }
  }));
  // 欠けた結果は保存させない
  if (failure) throw Object.assign(new Error(failure), { partial: [...scores] });
  return [...scores];
}

// メーカー名は、メーカーのページの名前にそろえる。ページがなければ代表作、
// 代表作もまだなければ（公開直後）収録作品のどれか 1 本から取る
async function addMakerNames(items: CatalogListItem[]): Promise<void> {
  const makers = await supabase.from('catalog_entities').select('id, key, name').eq('kind', 'maker').eq('status', 'published');
  if (makers.error) throw new Error(`catalog_entities query failed: ${makers.error.message}`);
  const byKey = new Map(makers.data.map((m) => [m.key as string, { id: m.id as string, name: m.name as string }]));
  for (const item of items) {
    const maker = byKey.get(item.makerKey);
    item.makerId = maker?.id ?? null;
    item.makerName = maker?.name ?? item.makerName;
  }

  const missing = items.filter((i) => !i.makerName);
  const SIZE = 100;
  for (let from = 0; from < missing.length; from += SIZE) {
    const chunk = missing.slice(from, from + SIZE);
    const order = await supabase.from('catalog_entities').select('id, catalog_video_order(video_id)')
      .in('id', chunk.map((i) => i.id)).limit(1, { referencedTable: 'catalog_video_order' });
    if (order.error) throw new Error(`catalog_entities query failed: ${order.error.message}`);
    const first = new Map((order.data as unknown as { id: string; catalog_video_order: { video_id: string }[] }[])
      .map((r) => [r.id, r.catalog_video_order[0]?.video_id]));
    const videos = await supabase.from('videos').select('id, maker').in('id', [...first.values()].filter(Boolean));
    if (videos.error) throw new Error(`videos query failed: ${videos.error.message}`);
    const makerOf = new Map(videos.data.map((v) => [v.id as string, v.maker as string | null]));
    for (const item of chunk) item.makerName = makerOf.get(first.get(item.id) ?? '') ?? null;
  }
}

/** 同じメーカーのほかの公開中シリーズ（作品数の多い順） */
export async function getSiblingSeries(entry: CatalogEntry, limit = 12): Promise<{ id: string; name: string }[]> {
  const { data, error } = await supabase.from('catalog_entities').select('id, name, catalog_stats(video_count)')
    .eq('kind', 'series').eq('maker_key', entry.makerKey).eq('status', 'published').neq('id', entry.id);
  if (error) throw new Error(`catalog_entities query failed: ${error.message}`);
  const rows = data as unknown as { id: string; name: string; catalog_stats: { video_count: number } | null }[];
  const count = (r: (typeof rows)[number]) => Number(r.catalog_stats?.video_count ?? 0);
  return rows.sort((a, b) => count(b) - count(a) || a.id.localeCompare(b.id)).slice(0, limit).map((r) => ({ id: r.id, name: r.name }));
}

const releaseMonth = new Intl.DateTimeFormat('ja-JP', { year: 'numeric', month: 'long', timeZone: 'Asia/Tokyo' });

/** 収録作品の発売月の範囲（発売前の作品があれば、そのことも書く）。発売日が分からなければ null */
export function releasePeriod({ firstReleased, latestReleased }: Pick<CatalogEntry, 'firstReleased' | 'latestReleased'>): string | null {
  if (!firstReleased || !latestReleased) return null;
  const first = releaseMonth.format(new Date(firstReleased));
  const latest = releaseMonth.format(new Date(latestReleased));
  const range = first === latest ? first : `${first}〜${latest}`;
  return new Date(latestReleased).getTime() > Date.now() ? `${range}発売（予定を含む）` : `${range}発売`;
}

/** シリーズならそのメーカー、メーカーならそのシリーズのうち、公開中のもの */
export async function getCatalogRelatives(kind: CatalogKind, entry: CatalogEntry): Promise<{ id: string; name: string }[]> {
  const query = supabase.from('catalog_entities').select('id, name').eq('status', 'published').order('name');
  const { data, error } = await (kind === 'maker'
    ? query.eq('kind', 'series').eq('maker_key', entry.key)
    : query.eq('kind', 'maker').eq('key', entry.makerKey));
  if (error) throw new Error(`catalog_entities query failed: ${error.message}`);
  return data ?? [];
}

export async function getCatalogVideoPage(id: string, page: number): Promise<ListedVideo[]> {
  const from = (page - 1) * PAGE_SIZE;
  const order = await supabase.from('catalog_video_order').select('video_id').eq('entity_id', id)
    .order('released_at', { ascending: false }).order('video_id', { ascending: false }).range(from, from + PAGE_SIZE - 1);
  if (order.error) throw new Error(`catalog_video_order query failed: ${order.error.message}`);
  const ids = order.data.map((r) => r.video_id as string);
  if (ids.length === 0) return [];
  const videos = await supabase.from('videos').select('id, title, thumbnail_url, image_urls, source, product_released_at').in('id', ids);
  if (videos.error) throw new Error(`videos query failed: ${videos.error.message}`);
  const byId = new Map((videos.data as ListedVideo[]).map((v) => [v.id, v]));
  return ids.flatMap((videoId) => byId.get(videoId) ?? []);
}

export type CatalogLinkMap = Partial<Record<CatalogKind, { id: string; name: string; href: string }>>;

/** 作品から張るリンク。取れなければリンクを出さない（作品の表示は止めない） */
export async function getCatalogLinks(videoId: string): Promise<CatalogLinkMap> {
  const { data, error } = await supabase.from('catalog_video_order').select('catalog_entities(id, kind, name)').eq('video_id', videoId);
  if (error) {
    console.error(`Failed to load catalog links (${error.code})`);
    return {};
  }
  const rows = data as unknown as { catalog_entities: { id: string; kind: CatalogKind; name: string } | null }[];
  return Object.fromEntries(rows.flatMap(({ catalog_entities: c }) => (c ? [[c.kind, { id: c.id, name: c.name, href: `${CATALOG[c.kind].path}/${c.id}` }]] : [])));
}
