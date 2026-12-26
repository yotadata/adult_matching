'use client';

import { useCallback, useState } from 'react';
import { watchLandscapeSample } from '@/utils/thumbnail';

/**
 * 横長の枠で、縦長のパッケージ画像をサンプル画像に差し替える。
 * 画像を読み込めたら measure に実寸を渡し、shown を表示する。
 */
export function useLandscapeSample(src: string | null) {
  // 元の URL を持つことで、作品が切り替わったときに差し替えを引き継がないようにする
  const [found, setFound] = useState<{ from: string; to: string } | null>(null);
  const shown = found && found.from === src ? found.to : src;

  const measure = useCallback((width: number, height: number) => {
    if (!src) return () => {};
    return watchLandscapeSample(src, width, height, (to) => setFound({ from: src, to }));
  }, [src]);

  return { shown, measure };
}
