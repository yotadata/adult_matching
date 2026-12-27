import { supabase } from '@/lib/supabase';

// 出演者詳細・タグ詳細の作品一覧（発売日の新しい順、SSR のページ送り）
export const PAGE_SIZE = 24;

export type ListedVideo = {
  id: string;
  title: string;
  thumbnail_url: string | null;
  image_urls: string[] | null;
  source: string | null;
  product_released_at: string | null;
};

const ORDER_TABLES = {
  tag: { table: 'tag_video_order', column: 'tag_id' },
  performer: { table: 'performer_video_order', column: 'performer_id' },
} as const;

/** ?page= の値を解釈する。指定なしは 1、数字として不正なら null */
export function parsePage(value: string | string[] | undefined): number | null {
  if (value === undefined) return 1;
  if (typeof value !== 'string' || !/^[1-9]\d{0,5}$/.test(value)) return null;
  return Number(value);
}

export function pageHref(basePath: string, page: number): string {
  return page === 1 ? basePath : `${basePath}?page=${page}`;
}

export function lastPageOf(total: number): number {
  return Math.max(1, Math.ceil(total / PAGE_SIZE));
}

export async function getVideoPage(
  kind: keyof typeof ORDER_TABLES,
  id: string,
  page: number,
): Promise<ListedVideo[]> {
  const { table, column } = ORDER_TABLES[kind];
  const from = (page - 1) * PAGE_SIZE;

  // 先に並び順の索引だけで ID を決め、videos 本体は表示する分しか読まない
  const order = await supabase
    .from(table)
    .select('video_id')
    .eq(column, id)
    .order('released_at', { ascending: false })
    .order('video_id', { ascending: false })
    .range(from, from + PAGE_SIZE - 1);
  // 失敗を「0 件」として返すと空のページが索引されるため、エラーにする
  if (order.error) throw new Error(`${table} query failed: ${order.error.message}`);

  const ids = order.data.map((r) => r.video_id as string);
  if (ids.length === 0) return [];

  const videos = await supabase
    .from('videos')
    .select('id, title, thumbnail_url, image_urls, source, product_released_at')
    .in('id', ids);
  if (videos.error) throw new Error(`videos query failed: ${videos.error.message}`);

  const byId = new Map((videos.data as ListedVideo[]).map((v) => [v.id, v]));
  return ids.flatMap((videoId) => byId.get(videoId) ?? []);
}
