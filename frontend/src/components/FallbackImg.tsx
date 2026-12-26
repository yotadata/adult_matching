'use client';

import { ImgHTMLAttributes, useEffect, useRef, useState } from 'react';
import { isJacket, isNowPrinting } from '@/utils/thumbnail';

type Props = Omit<ImgHTMLAttributes<HTMLImageElement>, 'src' | 'onError'> & {
  primary: string;
  fallback: string | null;
  /** 指定すると、ジャケット画像は表紙側（右）を見せる */
  posterSource?: string | null;
};

/** primary が NOW PRINTING か読み込み失敗なら fallback を表示する <img>。 */
export default function FallbackImg({ primary, fallback, alt = '', onLoad, posterSource, style, ...props }: Props) {
  const [failed, setFailed] = useState<string | null>(null);
  const src = fallback && failed === primary ? fallback : primary;
  const canFallback = !!fallback && src !== fallback;
  const imgRef = useRef<HTMLImageElement>(null);
  const [jacket, setJacket] = useState(false);
  const detectJacket = (img: HTMLImageElement) => {
    if (posterSource !== undefined) setJacket(isJacket(posterSource, img.naturalWidth, img.naturalHeight));
  };

  // ハイドレーション前に読み込みが終わると onLoad / onError が呼ばれないため、マウント時にも判定する
  useEffect(() => {
    const img = imgRef.current;
    if (canFallback && img?.complete && (!img.naturalWidth || isNowPrinting(img.naturalWidth, img.naturalHeight))) {
      setFailed(primary);
    } else if (img?.complete) {
      detectJacket(img);
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      {...props}
      src={src}
      alt={alt}
      ref={imgRef}
      style={jacket ? { ...style, objectPosition: 'right' } : style}
      onLoad={(e) => {
        const { naturalWidth, naturalHeight } = e.currentTarget;
        if (canFallback && isNowPrinting(naturalWidth, naturalHeight)) {
          setFailed(primary);
          return;
        }
        detectJacket(e.currentTarget);
        onLoad?.(e);
      }}
      onError={() => { if (canFallback) setFailed(primary); }}
    />
  );
}
