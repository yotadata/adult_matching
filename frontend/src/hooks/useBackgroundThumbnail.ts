'use client';

import { useEffect, useState } from 'react';
import { watchThumbnail } from '@/utils/thumbnail';

/** 背景画像に使うサムネイルURLを返す。primary が使えなければ fallback に切り替える。 */
export function useBackgroundThumbnail(primary: string | null, fallback: string | null): string | null {
  // 失敗した URL を持つことで、作品が切り替わったときに状態を引き継がないようにする
  const [failed, setFailed] = useState<string | null>(null);

  useEffect(() => {
    if (!primary || !fallback || primary === fallback) return;
    return watchThumbnail(primary, () => setFailed(primary));
  }, [primary, fallback]);

  return fallback && failed === primary ? fallback : primary;
}
