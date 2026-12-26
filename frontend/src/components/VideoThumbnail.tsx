'use client';

import { useState } from 'react';
import Image from 'next/image';
import { isNowPrinting, resolveThumbnail, thumbnailChain, type ThumbnailFallback } from '@/utils/thumbnail';
import { useLandscapeSample } from '@/hooks/useLandscapeSample';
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

function ThumbnailImage({ source, primary, fallback, alt = '', fill, className, sizes }: Omit<Props, 'thumbnailUrl' | 'imageUrls'> & { primary: string | null; fallback: ThumbnailFallback }) {
  const [src, setSrc] = useState(primary);
  const chain = thumbnailChain(primary, fallback);
  const next = src ? chain[chain.indexOf(src) + 1] : undefined;
  const { shown, measure } = useLandscapeSample(src);

  if (!src || !shown) {
    return (
      <span className={`${fill ? 'absolute inset-0' : ''} flex items-center justify-center text-[#8b949e] text-xs`}>
        No image
      </span>
    );
  }

  return (
    <Image
      src={shown}
      alt={alt}
      fill={fill}
      className={className}
      sizes={sizes}
      onLoad={(e) => {
        const { naturalWidth, naturalHeight } = e.currentTarget;
        if (next && isNowPrinting(naturalWidth, naturalHeight)) setSrc(next);
        else if (shown === src) measure(naturalWidth, naturalHeight);
      }}
      onError={() => {
        if (next) {
          setSrc(next);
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
