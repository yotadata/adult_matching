'use client';

import { useState } from 'react';
import Image from 'next/image';
import { isNowPrinting, resolveThumbnail } from '@/utils/thumbnail';
import { reportMediaError } from '@/lib/mediaError';

interface Props {
  source?: string | null;
  thumbnailUrl?: string | null;
  imageUrls?: string[] | null;
  alt?: string;
  fill?: boolean;
  className?: string;
  sizes?: string;
}

function ThumbnailImage({ source, primary, fallback, alt = '', fill, className, sizes }: Omit<Props, 'thumbnailUrl' | 'imageUrls'> & { primary: string | null; fallback: string | null }) {
  const [src, setSrc] = useState(primary);

  if (!src) {
    return (
      <span className={`${fill ? 'absolute inset-0' : ''} flex items-center justify-center text-[#656d76] text-xs`}>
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
      onLoad={(e) => {
        const { naturalWidth, naturalHeight } = e.currentTarget;
        if (fallback && src !== fallback && isNowPrinting(naturalWidth, naturalHeight)) setSrc(fallback);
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
