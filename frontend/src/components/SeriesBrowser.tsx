'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import CatalogCard from '@/components/CatalogCard';
import type { CatalogListItem } from '@/lib/catalog';

const GENRE_LIMIT = 16;
// 一覧に戻ったときに絞り込みを残す。URL に持たせると、入力のたびに page_view が数えられる
const STORAGE_KEY = 'series-filter';

const normalize = (s: string) => s.normalize('NFKC').toLowerCase().trim();

// メーカーごとにまとめる。並びは、シリーズの作品数の合計が多い順
function groupByMaker(items: CatalogListItem[]) {
  const groups = new Map<string, { key: string; name: string; makerId: string | null; total: number; items: CatalogListItem[] }>();
  for (const item of items) {
    let group = groups.get(item.makerKey);
    if (!group) {
      group = { key: item.makerKey, name: item.makerName ?? 'その他', makerId: item.makerId, total: 0, items: [] };
      groups.set(item.makerKey, group);
    }
    group.total += item.total;
    group.items.push(item);
  }
  return [...groups.values()].sort((a, b) => b.total - a.total || a.key.localeCompare(b.key));
}

export default function SeriesBrowser({ items }: { items: CatalogListItem[] }) {
  const [query, setQuery] = useState('');
  const [genre, setGenre] = useState('');

  useEffect(() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? '{}');
      if (typeof saved.query === 'string') setQuery(saved.query);
      if (typeof saved.genre === 'string') setGenre(saved.genre);
    } catch {
      // 保存できない環境では、絞り込みを残さないだけ
    }
  }, []);

  const change = (next: { query: string; genre: string }) => {
    setQuery(next.query);
    setGenre(next.genre);
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // 同上
    }
  };

  const counts = new Map<string, number>();
  for (const item of items) for (const g of item.genres) counts.set(g, (counts.get(g) ?? 0) + 1);
  const genres = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, GENRE_LIMIT).map(([g]) => g);
  // 一覧から消えたジャンルが保存されていても、空の画面にしない
  const activeGenre = genres.includes(genre) ? genre : '';

  const q = normalize(query);
  const shown = items.filter((i) =>
    (!activeGenre || i.genres.includes(activeGenre)) && (!q || normalize(`${i.name}\n${i.makerName ?? ''}`).includes(q)));

  const chip = (value: string, label: string) => (
    <button
      key={value}
      type="button"
      aria-pressed={activeGenre === value}
      onClick={() => change({ query, genre: value })}
      className={`shrink-0 rounded-full px-3 py-1 text-xs font-semibold transition-colors ${activeGenre === value ? 'bg-violet-600 text-white' : 'bg-[#21262d] text-[#8b949e] hover:text-[#e6edf3]'}`}
    >
      {label}
    </button>
  );

  return (
    <>
      <input
        type="search"
        value={query}
        maxLength={50}
        onChange={(e) => change({ query: e.target.value, genre })}
        aria-label="シリーズ名・メーカー名で検索"
        placeholder="シリーズ名・メーカー名で検索"
        className="mb-3 w-full max-w-md rounded-lg border border-[#30363d] bg-[#161b22] px-3 py-2 text-base sm:text-sm text-[#e6edf3] placeholder:text-[#656d76] focus:border-violet-500 focus:outline-none"
      />
      {genres.length > 0 && (
        <div role="group" aria-label="ジャンルで絞り込む" className="mb-4 flex gap-1.5 overflow-x-auto sm:flex-wrap">
          {chip('', '全て')}
          {genres.map((g) => chip(g, g))}
        </div>
      )}
      {(q || activeGenre) && <p role="status" className="mb-3 text-sm text-[#8b949e]">{shown.length.toLocaleString()} シリーズ</p>}

      {groupByMaker(shown).map((group) => (
        <section key={group.key} className="mb-6">
          <h2 className="mb-2 text-base font-bold text-[#e6edf3]">
            {group.makerId
              ? <Link href={`/makers/${group.makerId}`} prefetch={false} className="hover:text-violet-400">{group.name}</Link>
              : group.name}
          </h2>
          {/* スマホは 1 社 1 行で横に流す。広い画面はマウスで横に送りにくいので折り返す */}
          <ul className="flex gap-3 overflow-x-auto pb-1 sm:flex-wrap">
            {group.items.map((item) => (
              <li key={item.id} className="w-40 shrink-0 sm:w-48">
                <CatalogCard href={`/series/${item.id}`} name={item.name} total={item.total} cover={item.cover} sizes="(max-width: 640px) 160px, 192px" />
              </li>
            ))}
          </ul>
        </section>
      ))}
    </>
  );
}
