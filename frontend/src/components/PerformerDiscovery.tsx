import Link from 'next/link';
import VideoThumbnail from '@/components/VideoThumbnail';
import {
  PERFORMER_DISCOVERY_ALGORITHM,
  type DiscoveryPerformer,
  type PerformerDiscovery,
} from '@/lib/performerDiscovery';

type Props = { discovery: Promise<PerformerDiscovery | null> };

const yearMonth = (value: string) =>
  new Date(value).toLocaleDateString('ja-JP', { year: 'numeric', month: 'long', timeZone: 'Asia/Tokyo' });

/** 見出しの下に出す、配信時期と出演ジャンル */
export async function PerformerSummary({ discovery }: Props) {
  const data = await discovery;
  if (!data) return null;
  const { first_released_at: first, latest_released_at: latest, genres } = data;

  return (
    <div className="mt-3 space-y-2">
      {first && latest && (
        <p className="text-xs text-[#8b949e]">
          配信時期: {yearMonth(first) === yearMonth(latest) ? yearMonth(first) : `${yearMonth(first)} 〜 ${yearMonth(latest)}`}
        </p>
      )}
      {genres.length > 0 && (
        <ul aria-label="出演作に多いジャンル" data-nav-placement="performer_genres" className="flex flex-wrap gap-2">
          {genres.map((genre) => (
            <li key={genre.id}>
              <Link
                href={`/tags/${genre.id}`}
                prefetch={false}
                className="block px-3 py-1 rounded-full bg-[#21262d] border border-[#30363d] text-xs text-[#c9d1d9] hover:border-[#8b949e] transition-colors"
              >
                {genre.name}
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Section({ placement, title, children }: { placement: string; title: string; children: React.ReactNode }) {
  return (
    <section
      aria-labelledby={placement}
      data-rec-placement={placement}
      data-rec-algorithm={PERFORMER_DISCOVERY_ALGORITHM}
      className="mb-10"
    >
      <h2 id={placement} className="text-base font-bold text-[#e6edf3] mb-3">
        {title}
      </h2>
      {children}
    </section>
  );
}

function Performers({ performers }: { performers: DiscoveryPerformer[] }) {
  return (
    <ul className="grid grid-cols-3 sm:grid-cols-6 gap-3">
      {performers.map((p, i) => (
        <li key={p.id}>
          <Link href={`/performers/${p.id}`} prefetch={false} data-rec-position={i + 1} className="group block">
            <div className="relative w-full aspect-[7/10] rounded-lg overflow-hidden bg-[#21262d]">
              <VideoThumbnail
                source={p.source}
                thumbnailUrl={p.thumbnail_url}
                imageUrls={p.image_urls}
                alt=""
                fill
                poster
                sizes="(max-width: 640px) 66vw, 320px"
                className="object-cover group-hover:scale-105 transition-transform duration-200"
              />
            </div>
            <p className="mt-1.5 text-xs text-center text-[#c9d1d9] line-clamp-2 group-hover:text-violet-400 transition-colors">
              {p.name}
            </p>
          </Link>
        </li>
      ))}
    </ul>
  );
}

/** 作品一覧の下に出す回遊枠。該当がない区分は出さない */
export async function PerformerRecirculation({ discovery, name }: Props & { name: string }) {
  const data = await discovery;
  if (!data) return null;

  return (
    <>
      {data.costars.length > 0 && (
        <Section placement="performer_costars" title={`${name} と共演した女優`}>
          <Performers performers={data.costars} />
        </Section>
      )}
      {data.similar_performers.length > 0 && (
        <Section placement="performer_similar" title="出演ジャンルが近い女優">
          <Performers performers={data.similar_performers} />
        </Section>
      )}
      {data.videos.length > 0 && (
        <Section placement="performer_similar_videos" title="ジャンルが近い作品">
          <ul className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            {data.videos.map((v, i) => (
              <li key={v.id}>
                <Link href={`/videos/${v.id}`} prefetch={false} data-rec-position={i + 1} className="group block">
                  <div className="relative w-full aspect-[7/10] rounded-lg overflow-hidden bg-[#21262d]">
                    <VideoThumbnail
                      source={v.source}
                      thumbnailUrl={v.thumbnail_url}
                      imageUrls={v.image_urls}
                      alt={v.title}
                      fill
                      poster
                      sizes="(max-width: 640px) 100vw, 500px"
                      className="object-cover group-hover:scale-105 transition-transform duration-200"
                    />
                  </div>
                  <p className="mt-1.5 text-xs text-[#8b949e] line-clamp-2 leading-snug group-hover:text-violet-400 transition-colors">
                    {v.title}
                  </p>
                </Link>
              </li>
            ))}
          </ul>
        </Section>
      )}
    </>
  );
}
