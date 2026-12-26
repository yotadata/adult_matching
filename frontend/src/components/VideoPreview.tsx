'use client';

import { useEffect, useRef, useState } from 'react';
import VideoThumbnail from '@/components/VideoThumbnail';
import { reportMediaError } from '@/lib/mediaError';
import type { resolvePreview } from '@/lib/videoMeta';

interface Props {
  preview: ReturnType<typeof resolvePreview>;
  title: string;
  source?: string | null;
  thumbnailUrl?: string | null;
  imageUrls?: string[] | null;
}

/** 作品詳細のプレビュー。再生できない場合はサムネイルに切り替える */
export default function VideoPreview({ preview, title, source, thumbnailUrl, imageUrls }: Props) {
  const [failed, setFailed] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);

  const handleError = () => {
    if (preview) reportMediaError('video', preview.url, source);
    setFailed(true);
  };

  // ハイドレーション前に読み込みが失敗した場合は onError が呼ばれない
  useEffect(() => {
    if (videoRef.current?.error) handleError();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    // FANZA の埋め込みは中身が幅の 4:3 で固定なので、16:9 の枠に入れると中でスクロールしてしまう
    <div
      className={`w-full bg-black rounded-lg overflow-hidden relative mb-3 ${
        preview?.type === 'iframe' && !failed ? 'aspect-[4/3]' : 'aspect-[16/9]'
      }`}
    >
      {!preview || failed ? (
        <>
          <VideoThumbnail
            source={source}
            thumbnailUrl={thumbnailUrl}
            imageUrls={imageUrls}
            alt={title}
            fill
            className="object-contain"
            sizes="(max-width: 896px) 100vw, 864px"
          />
          <span className="absolute bottom-2 left-1/2 -translate-x-1/2 whitespace-nowrap rounded bg-black/70 px-2 py-0.5 text-xs text-white/80">
            サンプル動画はありません
          </span>
        </>
      ) : preview.type === 'mp4' ? (
        <video
          ref={videoRef}
          src={preview.url}
          poster={thumbnailUrl ?? undefined}
          controls
          playsInline
          preload="metadata"
          onError={handleError}
          className="absolute inset-0 w-full h-full"
        />
      ) : (
        <iframe
          scrolling="no"
          src={preview.url}
          title={title}
          frameBorder="0"
          allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share; fullscreen"
          loading="eager"
          className="absolute inset-0 w-full h-full"
        />
      )}
    </div>
  );
}
