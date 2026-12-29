'use client';

import { useEffect, useState } from 'react';
import { useLandscapeSample } from '@/hooks/useLandscapeSample';
import { sampleImageFor, thumbnailChain, watchThumbnail, type ThumbnailFallback } from '@/utils/thumbnail';

/** 背景画像に使うサムネイルURLを返す。使えないURLは順に次の予備へ切り替える。 */
export function useBackgroundThumbnail(primary: string | null, fallback: ThumbnailFallback): string | null {
  // 失敗した URL を持つことで、作品が切り替わったときに状態を引き継がないようにする
  const [failed, setFailed] = useState<string[]>([]);
  const chain = thumbnailChain(primary, fallback);
  const found = chain.findIndex((url) => !failed.includes(url));
  const index = found === -1 ? chain.length - 1 : found;
  const src = chain[index] ?? null;
  const hasNext = index < chain.length - 1;

  useEffect(() => {
    if (!src || !hasNext) return;
    return watchThumbnail(src, () => setFailed((prev) => [...prev, src]));
  }, [src, hasNext]);

  const { shown, measure } = useLandscapeSample(src);
  useEffect(() => {
    if (!src || !sampleImageFor(src)) return;
    // 背景画像は実寸が取れないので、同じ URL を Image で読み込んで測る
    let cancel = () => {};
    const img = new window.Image();
    img.onload = () => { cancel = measure(img.naturalWidth, img.naturalHeight); };
    img.src = src;
    return () => {
      img.onload = null;
      cancel();
    };
  }, [src, measure]);

  return shown;
}
