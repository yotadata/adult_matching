// 女優×ジャンルのページ。条件は DB の performer_tag_indexable だけで管理する。仕様: docs/features/performer_tag_pages.md
import { cache } from 'react';
import { supabase } from '@/lib/supabase';
import { PAGE_SIZE, type ListedVideo } from '@/lib/videoListing';

export type Counted = { id: string; name: string; count: number };
export type PerformerTagPage = {
  total: number;
  indexable: boolean;
  first_released: string | null;
  latest_released: string | null;
  video_ids: string[];
  series: Counted[];
  costars: Counted[];
};
export type PerformerGenre = { tag_id: string; name: string; video_count: number; indexable: boolean };

export const performerTagPath = (performerId: string, tagId: string) => `/performers/${performerId}/tags/${tagId}`;

// 作品の多い女優は、読み込まれていないと anon の 3 秒を超えることがある（本番で 2.8 秒、2 回目は 0.05 秒）。
// 打ち切られた回でデータは読み込まれるので、時間切れのときだけ 1 回やり直す
async function retryTimeout<T extends { error: { code?: string } | null }>(run: () => PromiseLike<T>): Promise<T> {
  const first = await run();
  return first.error?.code === '57014' ? run() : first;
}

// 失敗は例外にする（空や 404 にすると、ページが検索結果から消える）
export async function getPerformerTagPage(performerId: string, tagId: string, page: number): Promise<PerformerTagPage> {
  const { data, error } = await retryTimeout(() => supabase.rpc('get_performer_tag_page', {
    p_performer_id: performerId, p_tag_id: tagId, p_offset: (page - 1) * PAGE_SIZE, p_limit: PAGE_SIZE,
  }));
  if (error) throw new Error(`get_performer_tag_page failed: ${error.message}`);
  return data as PerformerTagPage;
}

export async function getVideosByIds(ids: string[]): Promise<ListedVideo[]> {
  if (ids.length === 0) return [];
  const { data, error } = await supabase
    .from('videos')
    .select('id, title, thumbnail_url, image_urls, source, product_released_at')
    .in('id', ids);
  if (error) throw new Error(`videos query failed: ${error.message}`);
  const byId = new Map((data as ListedVideo[]).map((v) => [v.id, v]));
  return ids.flatMap((id) => byId.get(id) ?? []);
}

/** 女優のジャンル（作品数の多い順）。取れなければ出さない（ページの表示は止めない） */
export const getPerformerGenres = cache(async (performerId: string): Promise<PerformerGenre[]> => {
  const { data, error } = await retryTimeout(() => supabase.rpc('get_performer_genres', { p_performer_id: performerId }));
  if (error) {
    console.error(`Failed to load performer genres (${error.code})`);
    return [];
  }
  return data as PerformerGenre[];
});

/** 同じジャンルの作品が多い、ほかの女優。取れなければ出さない */
export async function getTagPerformers(tagId: string, excludeId?: string): Promise<Counted[]> {
  const query = supabase
    .from('performer_tag_index')
    .select('video_count, performers(id, name)')
    .eq('tag_id', tagId);
  const { data, error } = await (excludeId ? query.neq('performer_id', excludeId) : query)
    .order('video_count', { ascending: false })
    .order('performer_id')
    .limit(10)
    // 一覧と一緒に待つので、返らないときは出さない
    .abortSignal(AbortSignal.timeout(2500));
  if (error) {
    console.error(`Failed to load tag performers (${error.code})`);
    return [];
  }
  const rows = data as unknown as { video_count: number; performers: { id: string; name: string } | null }[];
  return rows.flatMap((r) => (r.performers ? [{ ...r.performers, count: r.video_count }] : []));
}
