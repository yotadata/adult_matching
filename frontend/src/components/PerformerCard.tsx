'use client';

import Link from 'next/link';
import { useState } from 'react';

export type PerformerCardData = { id: string; name: string; image_url: string | null };

// 顔写真は最大 125px なので小さめの丸で出す。写真がない人は名前の頭文字
export default function PerformerCard({ performer, placement }: { performer: PerformerCardData; placement: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <Link
      href={`/performers/${performer.id}`}
      prefetch={false}
      data-nav-placement={placement}
      className="group flex min-w-0 flex-col items-center gap-2 rounded-lg p-2 transition-colors hover:bg-[#161b22]"
    >
      <span className="flex h-20 w-20 items-center justify-center overflow-hidden rounded-full border border-[#30363d] bg-[#21262d] text-2xl font-bold text-[#8b949e] group-hover:border-violet-500/60">
        {performer.image_url && !failed ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={performer.image_url} alt="" loading="lazy" onError={() => setFailed(true)} className="h-full w-full object-cover" />
        ) : (
          <span aria-hidden="true">{performer.name.charAt(0)}</span>
        )}
      </span>
      <span data-performer-name className="line-clamp-2 text-center text-xs font-medium leading-snug text-[#e6edf3] group-hover:text-violet-400">{performer.name}</span>
    </Link>
  );
}
