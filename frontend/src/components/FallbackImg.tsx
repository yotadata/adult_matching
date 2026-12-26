'use client';

import { ImgHTMLAttributes, useEffect, useRef, useState } from 'react';
import { isNowPrinting } from '@/utils/thumbnail';

type Props = Omit<ImgHTMLAttributes<HTMLImageElement>, 'src' | 'onError'> & {
  primary: string;
  fallback: string | null;
};

/** primary が NOW PRINTING か読み込み失敗なら fallback を表示する <img>。 */
export default function FallbackImg({ primary, fallback, alt = '', onLoad, ...props }: Props) {
  const [failed, setFailed] = useState<string | null>(null);
  const src = fallback && failed === primary ? fallback : primary;
  const canFallback = !!fallback && src !== fallback;
  const imgRef = useRef<HTMLImageElement>(null);

  // ハイドレーション前に読み込みが終わると onLoad / onError が呼ばれないため、マウント時にも判定する
  useEffect(() => {
    const img = imgRef.current;
    if (canFallback && img?.complete && (!img.naturalWidth || isNowPrinting(img.naturalWidth, img.naturalHeight))) {
      setFailed(primary);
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
          setFailed(primary);
          return;
        }
        onLoad?.(e);
      }}
      onError={() => { if (canFallback) setFailed(primary); }}
    />
  );
}
