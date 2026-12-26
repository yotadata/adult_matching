'use client';

import { ImgHTMLAttributes, useEffect, useRef, useState } from 'react';
import { isNowPrinting, thumbnailChain, type ThumbnailFallback } from '@/utils/thumbnail';

type Props = Omit<ImgHTMLAttributes<HTMLImageElement>, 'src' | 'onError'> & {
  primary: string;
  fallback: ThumbnailFallback;
};

/** NOW PRINTING か読み込み失敗なら、次の予備を表示する <img>。 */
export default function FallbackImg({ primary, fallback, alt = '', onLoad, ...props }: Props) {
  const [failed, setFailed] = useState<string[]>([]);
  const chain = thumbnailChain(primary, fallback);
  const found = chain.findIndex((url) => !failed.includes(url));
  const index = found === -1 ? chain.length - 1 : found;
  const src = chain[index] ?? primary;
  const canFallback = index < chain.length - 1;
  const showNext = () => setFailed((prev) => [...prev, src]);
  const imgRef = useRef<HTMLImageElement>(null);

  // ハイドレーション前に読み込みが終わると onLoad / onError が呼ばれないため、マウント時にも判定する
  useEffect(() => {
    const img = imgRef.current;
    if (canFallback && img?.complete && (!img.naturalWidth || isNowPrinting(img.naturalWidth, img.naturalHeight))) {
      showNext();
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      {...props}
      src={src}
      alt={alt}
      ref={imgRef}
      onLoad={(e) => {
        const { naturalWidth, naturalHeight } = e.currentTarget;
        if (canFallback && isNowPrinting(naturalWidth, naturalHeight)) {
          showNext();
          return;
        }
        onLoad?.(e);
      }}
      onError={() => { if (canFallback) showNext(); }}
    />
  );
}
