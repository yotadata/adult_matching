import { WorkCardThumb, WORK_CARD_TITLE } from '@/components/WorkCard';
import Link from 'next/link';
import VideoThumbnail from '@/components/VideoThumbnail';
import { supabase } from '@/lib/supabase';
import { RECOMMENDATION_ALGORITHM, type RelatedVideo } from '@/lib/relatedVideos';
import { buildSections, getExtraSections, type SectionContext } from '@/lib/videoSections';

/** 作品詳細の関連作品。サーバーで描画し、内部リンクを HTML に出力する */
export default async function RelatedVideos({ related, context }: { related: Promise<RelatedVideo[]>; context: SectionContext }) {
  const [rows, extras] = await Promise.all([related, getExtraSections(supabase, context)]);
  const sections = buildSections(context, rows, extras);

  return sections.map((section) => (
    <section
      key={section.placement}
      aria-labelledby={section.placement}
      data-rec-placement={section.placement}
      data-rec-algorithm={RECOMMENDATION_ALGORITHM}
      className="mt-10"
    >
      <div className="mb-3 flex items-start justify-between gap-3">
        <h2 id={section.placement} className="text-base font-bold text-[#e6edf3]">
          {section.title}
        </h2>
        {section.moreHref && (
          <Link
            href={section.moreHref}
            prefetch={false}
            data-nav-placement={`${section.placement}_all`}
            aria-label={`${section.title}をもっと見る`}
            className="shrink-0 text-sm text-violet-400 hover:underline"
          >
            もっと見る
          </Link>
        )}
      </div>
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
      {section.moreLinks && (
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-2">
          {section.moreLinks.map((link) => (
            <Link key={link.href} href={link.href} prefetch={false} data-nav-placement={`${section.placement}_all`} className="text-sm text-violet-400 hover:underline">
              {link.label}
            </Link>
          ))}
        </div>
      )}
    </section>
  ));
}
