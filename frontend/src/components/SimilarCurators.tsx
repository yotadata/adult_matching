'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { supabase } from '@/lib/supabase';

export type SimilarCurator = {
  username: string;
  display_name: string;
  avatar_url: string | null;
  tags: string[];
  performers: string[];
};

/** 公開リストの中身が似ている人。見出しは本人が見ているかで変える */
export default function SimilarCurators({ ownerUserId, ownerName, curators }: { ownerUserId: string; ownerName: string; curators: SimilarCurator[] }) {
  const [isOwner, setIsOwner] = useState(false);

  useEffect(() => {
    supabase.auth.getUser().then(({ data }) => setIsOwner(data.user?.id === ownerUserId));
  }, [ownerUserId]);

  if (curators.length === 0) return null;

  return (
    <section aria-labelledby="similar-curators" data-nav-placement="similar_curators" className="mt-12">
      <h2 id="similar-curators" className="text-base font-bold text-[#e6edf3]">
        {isOwner ? 'あなたに似ている人' : `${ownerName}さんと好みが似ている人`}
      </h2>
      <p className="text-xs text-[#8b949e] mt-1 mb-3">公開リストに入っているジャンルや出演者の重なりから選んでいます</p>
      <ul className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {curators.map((c) => (
          <li key={c.username}>
            <Link
              href={`/u/${c.username}`}
              prefetch={false}
              className="flex items-center gap-3 h-full rounded-xl border border-[#30363d] bg-[#161b22] p-3 hover:border-violet-500/50 transition-colors"
            >
              {c.avatar_url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={c.avatar_url} alt="" className="w-10 h-10 shrink-0 rounded-full object-cover" />
              ) : (
                <span className="w-10 h-10 shrink-0 rounded-full bg-violet-500/20 flex items-center justify-center font-black text-violet-400">
                  {c.display_name.charAt(0)}
                </span>
              )}
              <span className="min-w-0">
                <span className="block text-sm font-bold text-[#e6edf3] truncate">{c.display_name}</span>
                <span className="block text-xs text-[#8b949e] line-clamp-2">共通: {[...c.performers, ...c.tags].join('・')}</span>
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
