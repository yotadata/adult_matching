import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';

/** 作品ページ（関連作品がある）への導線。今の画面を残すため新しいタブで開く */
export default function VideoPageLink({ videoId, placement, className }: { videoId: string; placement: string; className: string }) {
  return (
    <Link
      href={`/videos/${videoId}`}
      target="_blank"
      rel="noopener"
      prefetch={false}
      data-nav-placement={placement}
      onPointerDownCapture={(e) => e.stopPropagation()}
      className={`inline-flex items-center gap-1 text-xs font-bold hover:underline ${className}`}
    >
      作品ページ・関連作品を見る
      <ArrowUpRight size={12} />
    </Link>
  );
}
