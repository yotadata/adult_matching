import { WorkCardThumb, WORK_CARD_TITLE } from '@/components/WorkCard';
import Link from 'next/link';
import Pagination from '@/components/Pagination';
import VideoThumbnail from '@/components/VideoThumbnail';
import { ListedVideo } from '@/lib/videoListing';

// 作品グリッドとページ送り（リンクは SSR で出力する）
export default function VideoListing({
  videos,
  basePath,
  page,
  lastPage,
}: {
  videos: ListedVideo[];
  basePath: string;
  page: number;
  lastPage: number;
}) {
  return (
    <>
      {videos.length > 0 ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-4 mb-10">
          {videos.map((v) => (
            <Link key={v.id} href={`/videos/${v.id}`} className="group block">
              <WorkCardThumb className="rounded-lg">
                <VideoThumbnail
                  source={v.source}
                  thumbnailUrl={v.thumbnail_url}
                  imageUrls={v.image_urls}
                  alt={v.title}
                  fill
                  sizes="(max-width: 640px) 50vw, (max-width: 768px) 33vw, 25vw"
                  className="object-cover group-hover:scale-105 transition-transform duration-200"
                />
              </WorkCardThumb>
              <p className={`mt-1.5 ${WORK_CARD_TITLE} group-hover:text-violet-400 transition-colors`}>
                {v.title}
              </p>
              {v.product_released_at && (
                <p className="text-xs text-[#8b949e] mt-0.5">
                  {new Date(v.product_released_at).toLocaleDateString('ja-JP')}
                </p>
              )}
            </Link>
          ))}
        </div>
      ) : (
        <p className="text-sm text-[#8b949e] my-10">作品が見つかりませんでした。</p>
      )}

      <Pagination basePath={basePath} page={page} lastPage={lastPage} />
    </>
  );
}
