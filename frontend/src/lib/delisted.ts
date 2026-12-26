import type { SupabaseClient } from '@supabase/supabase-js';

/** 渡した作品のうち配信終了のものを返す。取得に失敗した場合は空（一覧の表示は止めない） */
export async function fetchDelistedIds(client: SupabaseClient, ids: string[]): Promise<Set<string>> {
  const found = new Set<string>();
  for (let i = 0; i < ids.length; i += 100) {
    const { data, error } = await client
      .from('videos')
      .select('id')
      .in('id', ids.slice(i, i + 100))
      .not('delisted_at', 'is', null);
    if (error) {
      console.error('Failed to fetch delisted videos:', error.message);
      return found;
    }
    for (const row of data ?? []) found.add(String(row.id));
  }
  return found;
}
