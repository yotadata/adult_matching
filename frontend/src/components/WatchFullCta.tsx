'use client';

import { useEffect, useRef, useState } from 'react';
import FanzaLinkButton from '@/components/FanzaLinkButton';

/** サンプル直下の「全編を見る」。画面の外に出たら、画面下に固定して出す */
export default function WatchFullCta({ href, videoId }: { href: string; videoId: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [hidden, setHidden] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const observer = new IntersectionObserver(([entry]) => setHidden(!entry.isIntersecting));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return (
    <>
      <div ref={ref}>
        <FanzaLinkButton href={href} videoId={videoId} />
      </div>
      {hidden && (
        <div className="fixed inset-x-0 bottom-[calc(3.5rem+env(safe-area-inset-bottom))] sm:bottom-0 z-40 border-t border-[#30363d] bg-[#0d1117]/95 px-4 py-3">
          <div className="mx-auto max-w-2xl">
            <FanzaLinkButton href={href} videoId={videoId} placement="video_detail_sticky" />
          </div>
        </div>
      )}
    </>
  );
}
