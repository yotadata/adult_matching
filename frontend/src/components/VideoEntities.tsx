'use client';

import { useEffect, useState } from 'react';
import { supabase } from '@/lib/supabase';
import EntityLinks from '@/components/EntityLinks';
import VideoPageLink from '@/components/VideoPageLink';
import CatalogLinks from '@/components/CatalogLinks';

type Entity = { id: string; name: string };
type Joined = Entity | Entity[] | null;

/** 出演者・タグを持たない一覧データの小窓向け。開いた 1 作品分だけ取得する */
export default function VideoEntities({ videoId, placement, linkClassName }: { videoId: string; placement: string; linkClassName: string }) {
  const [performers, setPerformers] = useState<Entity[]>([]);
  const [tags, setTags] = useState<Entity[]>([]);

  useEffect(() => {
    let cancelled = false;
    setPerformers([]);
    setTags([]);
    Promise.all([
      supabase.from('video_performers').select('performers(id, name)').eq('video_id', videoId),
      supabase.from('video_tags').select('tags(id, name)').eq('video_id', videoId),
    ]).then(([perf, tg]) => {
      if (cancelled) return;
      // 非公開の出演者は RLS で null になるので除く
      setPerformers(((perf.data ?? []) as { performers: Joined }[]).flatMap((r) => r.performers ?? []));
      setTags(((tg.data ?? []) as { tags: Joined }[]).flatMap((r) => r.tags ?? []));
    });
    return () => { cancelled = true; };
  }, [videoId]);

  return (
    <div className="flex flex-col gap-1.5">
      <VideoPageLink videoId={videoId} placement={placement} className={linkClassName} />
      <CatalogLinks videoId={videoId} placement={placement} className="rounded-full bg-violet-600/70 px-2 py-1 text-[11px] font-bold text-white" />
      {performers.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          <EntityLinks items={performers} kind="performers" placement={placement} className="rounded-full bg-pink-500/70 px-2 py-1 text-[11px] font-bold text-white" />
        </div>
      )}
      {tags.length > 0 && (
        <div className="flex flex-wrap gap-1.5 max-h-20 overflow-y-auto">
          <EntityLinks items={tags} kind="tags" placement={placement} className="rounded-full bg-purple-600/60 px-2 py-1 text-[11px] font-bold text-white" />
        </div>
      )}
    </div>
  );
}
