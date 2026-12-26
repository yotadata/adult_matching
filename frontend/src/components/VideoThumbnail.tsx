'use client';

import { useState } from 'react';
import Image from 'next/image';
import { isJacket, isNowPrinting, resolveThumbnail } from '@/utils/thumbnail';
import { reportMediaError } from '@/lib/mediaError';

interface Props {
  source?: string | null;
  thumbnailUrl?: string | null;
  imageUrls?: string[] | null;
  alt?: string;
  fill?: boolean;
  className?: string;
  sizes?: string;
  /** 縦長の枠で、ジャケット画像の表紙側を見せる */
  poster?: boolean;
}

function ThumbnailImage({ source, primary, fallback, alt = '', fill, className, sizes, poster }: Omit<Props, 'thumbnailUrl' | 'imageUrls'> & { primary: string | null; fallback: string | null }) {
  const [src, setSrc] = useState(primary);
  const [jacket, setJacket] = useState(false);

  if (!src) {
    return (
      <span className={`${fill ? 'absolute inset-0' : ''} flex items-center justify-center text-[#8b949e] text-xs`}>
        No image
      </span>
    );
  }

  return (
    <Image
      src={src}
      alt={alt}
      fill={fill}
      className={className}
      sizes={sizes}
      style={jacket ? { objectPosition: 'right' } : undefined}
      onLoad={(e) => {
        const { naturalWidth, naturalHeight } = e.currentTarget;
        if (fallback && src !== fallback && isNowPrinting(naturalWidth, naturalHeight)) setSrc(fallback);
        else if (poster) setJacket(isJacket(source, naturalWidth, naturalHeight));
      }}
      onError={() => {
        if (fallback && src !== fallback) {
          setSrc(fallback);
          return;
        }
        reportMediaError('image', src, source);
        setSrc(null);
      }}
    />
  );
}

export default function VideoThumbnail({ thumbnailUrl, imageUrls, ...props }: Props) {
  const { primary, fallback } = resolveThumbnail({ source: props.source, thumbnail_url: thumbnailUrl, image_urls: imageUrls });
  // key で URL が変わったときに失敗状態を引き継がないようにする
  return <ThumbnailImage key={primary ?? 'none'} primary={primary} fallback={fallback} {...props} />;
}
