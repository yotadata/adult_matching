// 作品詳細の関連作品。DB の get_related_videos を 1 回だけ呼ぶ。仕様: docs/features/related_videos.md
import type { SupabaseClient } from '@supabase/supabase-js';

export const RECOMMENDATION_ALGORITHM = 'rule_v1';
const TIMEOUT_MS = 2500;

export const RELATED_SECTIONS = [
  { key: 'series', placement: 'related_series', title: '同じシリーズの作品' },
  { key: 'performer', placement: 'related_performer', title: '同じ出演者の作品' },
  { key: 'similar', placement: 'related_similar', title: 'ジャンルが近い作品' },
] as const;

export type RelatedVideo = {
  section: (typeof RELATED_SECTIONS)[number]['key'];
  pos: number;
  id: string;
  title: string;
  thumbnail_url: string | null;
  image_urls: string[] | null;
  source: string | null;
  product_released_at: string | null;
};

/** 表示する作品がある区分だけを、決まった順で返す */
export function groupRelated(rows: RelatedVideo[]) {
  return RELATED_SECTIONS.map((section) => ({
    ...section,
    videos: rows.filter((r) => r.section === section.key).sort((a, b) => a.pos - b.pos),
  })).filter((section) => section.videos.length > 0);
}

/** 失敗や時間切れは空で返し、作品ページの表示は止めない */
export async function getRelatedVideos(client: SupabaseClient, videoId: string): Promise<RelatedVideo[]> {
  try {
    const { data, error } = await client
      .rpc('get_related_videos', { p_video_id: videoId, p_limit: 6 })
      .abortSignal(AbortSignal.timeout(TIMEOUT_MS));
    if (error) {
      console.warn(`get_related_videos failed (${error.code})`);
      return [];
    }
    return Array.isArray(data) ? (data as RelatedVideo[]) : [];
  } catch {
    console.warn('get_related_videos failed');
    return [];
  }
}
