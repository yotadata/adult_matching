'use client';

import Link from 'next/link';
import { useState } from 'react';

export type TagItem = { id: string; name: string; video_count: number };

const FIRST = 100;

function Chips({ tags, small }: { tags: TagItem[]; small?: boolean }) {
  return (
    <div className="flex flex-wrap gap-2">
      {tags.map((tag) => (
        <Link
          key={tag.id}
          href={`/tags/${tag.id}`}
          prefetch={false}
          className={`inline-flex items-center gap-1 rounded-full border border-violet-700/30 bg-violet-900/20 px-3 py-1.5 text-violet-300 transition-colors hover:border-violet-600/60 hover:bg-violet-900/40 hover:text-violet-200 ${small ? 'text-xs' : 'text-sm font-medium'}`}
        >
          {tag.name}
          {tag.video_count > 0 && <span className="text-xs font-normal text-violet-500">{tag.video_count.toLocaleString('ja-JP')}</span>}
        </Link>
      ))}
    </div>
  );
}

// 検索していないときも全ジャンルのリンクを HTML に残す（多い分は折りたたむ）
export default function TagCloud({ genres, specs }: { genres: TagItem[]; specs: TagItem[] }) {
  const [query, setQuery] = useState('');
  const key = query.trim().normalize('NFKC').toLowerCase();
  const matches = key ? [...genres, ...specs].filter((t) => t.name.normalize('NFKC').toLowerCase().includes(key)) : [];

  return (
    <>
      <input
        type="search"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        aria-label="ジャンル名で検索"
        placeholder="ジャンル名で検索"
        className="mb-4 w-full max-w-md rounded-lg border border-[#30363d] bg-[#161b22] px-3 py-2 text-base text-[#e6edf3] placeholder:text-[#656d76] focus:border-violet-500 focus:outline-none sm:text-sm"
      />

      {key ? (
        <div className="mb-8">
          {matches.length > 0 ? <Chips tags={matches} /> : <p className="text-sm text-[#8b949e]">該当するジャンルがありません。</p>}
        </div>
      ) : (
        <>
          <Chips tags={genres.slice(0, FIRST)} />
          {genres.length > FIRST && (
            <details className="mt-4">
              <summary className="cursor-pointer text-sm font-bold text-violet-300">すべて表示（あと{(genres.length - FIRST).toLocaleString('ja-JP')}件）</summary>
              <div className="mt-3">
                <Chips tags={genres.slice(FIRST)} />
              </div>
            </details>
          )}
          {specs.length > 0 && (
            <section className="mt-8 mb-8">
              <h2 className="mb-3 text-sm font-bold text-[#8b949e]">画質・配信形式で探す</h2>
              <Chips tags={specs} small />
            </section>
          )}
        </>
      )}
    </>
  );
}
