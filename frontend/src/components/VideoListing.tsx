import Link from 'next/link';
import VideoThumbnail from '@/components/VideoThumbnail';
import { ListedVideo, pageHref } from '@/lib/videoListing';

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
  // 先頭と現在の前後だけを出す。深いページほど読み込みが重いため末尾へのリンクは置かない
  const numbers = [...new Set([1, page - 2, page - 1, page, page + 1, page + 2])]
    .filter((n) => n >= 1 && n <= lastPage);
  const linkClass = 'min-w-9 rounded-md border border-[#30363d] px-3 py-1.5 text-center text-[#8b949e] hover:text-violet-400';

  return (
    <>
      {videos.length > 0 ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-4 mb-10">
          {videos.map((v) => (
            <Link key={v.id} href={`/videos/${v.id}`} className="group block">
              <div
                className="relative w-full rounded-lg overflow-hidden bg-[#21262d]"
                style={{ paddingBottom: '65%' }}
              >
                <VideoThumbnail
                  source={v.source}
                  thumbnailUrl={v.thumbnail_url}
                  imageUrls={v.image_urls}
                  alt={v.title}
                  fill
                  sizes="(max-width: 640px) 50vw, (max-width: 768px) 33vw, 25vw"
                  className="object-cover group-hover:scale-105 transition-transform duration-200"
                />
              </div>
              <p className="mt-1.5 text-xs text-[#8b949e] line-clamp-2 leading-snug group-hover:text-violet-400 transition-colors">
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

      {lastPage > 1 && (
        <nav aria-label="ページ送り" className="mb-10 flex flex-wrap items-center justify-center gap-2 text-sm">
          {page > 1 && (
            <Link href={pageHref(basePath, page - 1)} rel="prev" prefetch={false} className={linkClass}>
              前へ
            </Link>
          )}
          {numbers.map((n, i) => (
            <span key={n} className="flex items-center gap-2">
              {i > 0 && n - numbers[i - 1] > 1 && <span className="text-[#8b949e]">…</span>}
              {n === page ? (
                <span aria-current="page" className="min-w-9 rounded-md bg-violet-600 px-3 py-1.5 text-center font-bold text-white">
                  {n}
                </span>
              ) : (
                <Link href={pageHref(basePath, n)} prefetch={false} className={linkClass}>
                  {n}
                </Link>
              )}
            </span>
          ))}
          {page < lastPage && (
            <Link href={pageHref(basePath, page + 1)} rel="next" prefetch={false} className={linkClass}>
              次へ
            </Link>
          )}
        </nav>
      )}
    </>
  );
}
