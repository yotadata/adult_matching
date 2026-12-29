import Link from 'next/link';
import { supabase } from '@/lib/supabase';
import { performerFacts, workSummary, type Work } from '@/lib/pageFacts';
import type { PerformerDiscovery } from '@/lib/performerDiscovery';
import { getPerformerGenres } from '@/lib/performerTags';

// 作品がこの本数以下なら、1 本ごとの情報も並べる
const FEW_WORKS = 4;

async function getWorks(ids: string[]): Promise<Work[]> {
  const { data, error } = await supabase.from('videos')
    .select('id, title, maker, series, duration_seconds, product_released_at').in('id', ids).abortSignal(AbortSignal.timeout(2500));
  if (error) {
    console.error(`Failed to load works (${error.code})`);
    return [];
  }
  const byId = new Map((data as Work[]).map((w) => [w.id, w]));
  return ids.flatMap((id) => byId.get(id) ?? []);
}

/** 女優の紹介の文。取れなかった項目は省く */
export default async function PerformerAbout({ performerId, name, total, videoIds, discovery }: {
  performerId: string;
  name: string;
  total: number;
  videoIds: string[];
  discovery: Promise<PerformerDiscovery | null>;
}) {
  const [data, genres, works] = await Promise.all([
    discovery,
    getPerformerGenres(performerId),
    total <= FEW_WORKS ? getWorks(videoIds) : Promise.resolve([]),
  ]);
  const facts = performerFacts({
    name,
    total,
    firstReleasedAt: data?.first_released_at,
    latestReleasedAt: data?.latest_released_at,
    genres,
    costars: data?.costars.map((c) => c.name) ?? [],
  });

  return (
    <section className="mb-8">
      <h2 className="mb-2 text-base font-bold text-[#e6edf3]">{name}について</h2>
      <p className="text-sm leading-relaxed text-[#8b949e]">{facts.join('')}</p>
      {works.length > 0 && (
        <ul className="mt-3 space-y-2 text-sm text-[#8b949e]">
          {works.map((work) => (
            <li key={work.id}>
              <Link href={`/videos/${work.id}`} prefetch={false} className="text-[#c9d1d9] hover:text-violet-400">{work.title}</Link>
              <p className="text-xs">{workSummary(work)}</p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
