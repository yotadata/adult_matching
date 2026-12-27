import { WorkCardThumb, WORK_CARD_TITLE } from '@/components/WorkCard';
import Link from 'next/link';
import VideoThumbnail from '@/components/VideoThumbnail';
import { RECOMMENDATION_ALGORITHM, groupRelated, type RelatedVideo } from '@/lib/relatedVideos';

/** 作品詳細の関連作品。サーバーで描画し、内部リンクを HTML に出力する */
export default async function RelatedVideos({ related, seriesHref }: { related: Promise<RelatedVideo[]>; seriesHref?: string }) {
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
              <WorkCardThumb className="rounded-lg">
                <VideoThumbnail
                  source={v.source}
                  thumbnailUrl={v.thumbnail_url}
                  imageUrls={v.image_urls}
                  alt={v.title}
                  fill
                  sizes="(max-width: 640px) 50vw, 280px"
                  className="object-cover group-hover:scale-105 transition-transform duration-200"
                />
              </WorkCardThumb>
              <p className={`mt-1.5 ${WORK_CARD_TITLE} group-hover:text-violet-400 transition-colors`}>
                {v.title}
              </p>
            </Link>
          </li>
        ))}
      </ul>
      {section.key === 'series' && seriesHref && (
        <Link href={seriesHref} prefetch={false} data-nav-placement="related_series_all" className="mt-3 inline-block text-sm text-violet-400 hover:underline">
          このシリーズの作品をすべて見る
        </Link>
      )}
    </section>
  ));
}
