import Link from 'next/link';
import VideoThumbnail from '@/components/VideoThumbnail';
import { WorkCardThumb } from '@/components/WorkCard';
import type { CatalogCover } from '@/lib/catalog';

/** メーカー・シリーズの一覧のカード */
export default function CatalogCard({ href, name, total, cover, sizes }: { href: string; name: string; total: number; cover: CatalogCover | null; sizes: string }) {
  return (
    <Link href={href} prefetch={false} className="group block">
      {cover && (
        <WorkCardThumb className="rounded-lg">
          {/* 名前を下に出すので、画像は読み上げない */}
          <VideoThumbnail
            source={cover.source}
            thumbnailUrl={cover.thumbnail_url}
            imageUrls={cover.image_urls}
            alt=""
            fill
            sizes={sizes}
            className="object-cover group-hover:scale-105 transition-transform duration-200"
          />
        </WorkCardThumb>
      )}
      <p className="mt-1.5 text-sm text-[#e6edf3] line-clamp-2 group-hover:text-violet-400">{name}</p>
      <p className="text-xs text-[#8b949e]">{total.toLocaleString()} 作品</p>
    </Link>
  );
}
