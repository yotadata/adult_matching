'use client';

import { useEffect, useRef } from 'react';
import { trackViewItem } from '@/lib/analytics';

/** 作品詳細ページの view_item。pageKey は重複防止にだけ使い、送信しない */
export default function ViewItemTracker({ pageKey, productUrl }: { pageKey: string; productUrl: string | null }) {
  const sent = useRef<string | null>(null);

  useEffect(() => {
    if (sent.current === pageKey) return;
    sent.current = pageKey;
    trackViewItem(productUrl, 'page');
  }, [pageKey, productUrl]);

  return null;
}
