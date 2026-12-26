import Link from 'next/link';
import VideoThumbnail from '@/components/VideoThumbnail';
import { RECOMMENDATION_ALGORITHM, groupRelated, type RelatedVideo } from '@/lib/relatedVideos';

/** 作品詳細の関連作品。サーバーで描画し、内部リンクを HTML に出力する */
export default async function RelatedVideos({ related }: { related: Promise<RelatedVideo[]> }) {
  const sections = groupRelated(await related);

  return sections.map((section) => (
    <section
      key={section.key}
      aria-labelledby={section.placement}
      data-rec-placement={section.placement}
      data-rec-algorithm={RECOMMENDATION_ALGORITHM}
      className="mt-10"
    >
      <h2 id={section.placement} className="text-base font-bold text-[#e6edf3] mb-3">
        {section.title}
      </h2>
      <ul className="grid grid-cols-2 sm:grid-cols-3 gap-4">
        {section.videos.map((v, i) => (
          <li key={v.id}>
            {/* 画面内の全カードを先読みすると関数の実行と DB 参照が増えるため、prefetch は切る */}
            <Link href={`/videos/${v.id}`} prefetch={false} data-rec-position={i + 1} className="group block">
              <div className="relative w-full aspect-[7/10] rounded-lg overflow-hidden bg-[#21262d]">
                <VideoThumbnail
                  source={v.source}
                  thumbnailUrl={v.thumbnail_url}
                  imageUrls={v.image_urls}
                  alt={v.title}
                  fill
                  poster
                  sizes="(max-width: 640px) 100vw, 440px"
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
    </section>
  ));
}
