// 女優ページの回遊枠。DB の get_performer_discovery を 1 回だけ呼ぶ。仕様: docs/features/performer_discovery.md
import type { SupabaseClient } from '@supabase/supabase-js';

export const PERFORMER_DISCOVERY_ALGORITHM = 'performer_rule_v1';
const TIMEOUT_MS = 2500;

type Thumbnail = {
  thumbnail_url: string | null;
  image_urls: string[] | null;
  source: string | null;
};

export type DiscoveryPerformer = Thumbnail & { id: string; name: string };
export type DiscoveryVideo = Thumbnail & { id: string; title: string };

export type PerformerDiscovery = {
  first_released_at: string | null;
  latest_released_at: string | null;
  genres: { id: string; name: string }[];
  costars: DiscoveryPerformer[];
  similar_performers: DiscoveryPerformer[];
  videos: DiscoveryVideo[];
};

/** 失敗や時間切れは null で返し、女優ページの表示は止めない */
export async function getPerformerDiscovery(
  client: SupabaseClient,
  performerId: string,
): Promise<PerformerDiscovery | null> {
  try {
    const { data, error } = await client
      .rpc('get_performer_discovery', { p_performer_id: performerId })
      .abortSignal(AbortSignal.timeout(TIMEOUT_MS));
    if (error) {
      console.warn(`get_performer_discovery failed (${error.code})`);
      return null;
    }
    return (data as PerformerDiscovery | null) ?? null;
  } catch {
    console.warn('get_performer_discovery failed');
    return null;
  }
}
