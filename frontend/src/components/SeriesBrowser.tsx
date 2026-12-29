'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import CatalogCard from '@/components/CatalogCard';
import Pagination from '@/components/Pagination';
import { loadAllSeries } from '@/app/series/actions';
import type { CatalogListItem } from '@/lib/catalog';
import { groupByMaker } from '@/lib/seriesGroups';

// 一覧に戻ったときに絞り込みを残す。URL に持たせると、入力のたびに page_view が数えられる
const STORAGE_KEY = 'series-filter';

const normalize = (s: string) => s.normalize('NFKC').toLowerCase().trim();

// 詳細から戻ったときに、最初の描画から同じ一覧を出す（短い一覧を出すと、スクロール位置が戻らない）。
// ブラウザの操作でだけ書き換えるので、サーバーでは常に空
let kept: { query: string; genre: string; open: string[] } = { query: '', genre: '', open: [] };
let keptAll: CatalogListItem[] | null = null;

// 広い画面で、閉じている行に出す件数（sm は 3、lg 以上は 4。4 件は 772px ないと 2 行になる）
const hiddenClass = (index: number) => (index >= 4 ? 'sm:hidden' : index === 3 ? 'sm:hidden lg:block' : '');

type Props = {
  // このページに出すシリーズ
  items: CatalogListItem[];
  // ジャンルの選択肢。全シリーズから作る
  genres: string[];
  page: number;
  lastPage: number;
};

export default function SeriesBrowser({ items, genres, page, lastPage }: Props) {
  const [query, setQuery] = useState(kept.query);
  const [genre, setGenre] = useState(kept.genre);
  const [open, setOpen] = useState<string[]>(kept.open);
  const [all, setAll] = useState<CatalogListItem[] | null>(keptAll);
  const [failed, setFailed] = useState(false);
  const loading = useRef(false);

  // 絞り込みは全シリーズが対象。必要になったときに一度だけ読み込む
  const load = useCallback(() => {
    if (loading.current) return;
    loading.current = true;
    setFailed(false);
    loadAllSeries().then((loaded) => {
      keptAll = loaded;
      setAll(loaded);
    }).catch(() => {
      loading.current = false;
      setFailed(true);
    });
  }, []);

  useEffect(() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? '{}');
      if (typeof saved.query === 'string') setQuery(saved.query);
      if (typeof saved.genre === 'string') setGenre(saved.genre);
      if (Array.isArray(saved.open)) setOpen(saved.open);
    } catch {
      // 保存できない環境では、絞り込みを残さないだけ
    }
  }, []);

  const change = (patch: Partial<{ query: string; genre: string; open: string[] }>) => {
    const next = { query, genre, open, ...patch };
    setQuery(next.query);
    setGenre(next.genre);
    setOpen(next.open);
    kept = next;
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // 同上
    }
  };

  // 一覧から消えたジャンルが保存されていても、空の画面にしない
  const activeGenre = genres.includes(genre) ? genre : '';

  const q = normalize(query);
  const filtering = q !== '' || activeGenre !== '';
  // 読み込みが終わるまでは、このページの分を出したままにする
  const ready = filtering && all !== null;
  const shown = !ready ? items : all.filter((i) =>
    (!activeGenre || i.genres.includes(activeGenre)) && (!q || normalize(`${i.name}\n${i.makerName ?? ''}`).includes(q)));

  useEffect(() => {
    if (filtering) load();
  }, [filtering, load]);

  const chip = (value: string, label: string) => (
    <button
      key={value}
      type="button"
      aria-pressed={activeGenre === value}
      onClick={() => change({ genre: value })}
      className={`shrink-0 rounded-full px-3 py-1 text-xs font-semibold transition-colors ${activeGenre === value ? 'bg-violet-600 text-white' : 'bg-[#21262d] text-[#8b949e] hover:text-[#e6edf3]'}`}
    >
      {label}
    </button>
  );

  return (
    <>
      <input
        type="search"
        onFocus={load}
        value={query}
        maxLength={50}
        onChange={(e) => change({ query: e.target.value })}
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
      {ready && <p role="status" className="mb-3 text-sm text-[#8b949e]">{shown.length.toLocaleString()} シリーズ</p>}
      {filtering && !ready && !failed && <p role="status" className="mb-3 text-sm text-[#8b949e]">読み込み中…</p>}
      {filtering && failed && (
        <p role="alert" className="mb-3 text-sm text-[#8b949e]">
          絞り込みを読み込めませんでした。
          <button type="button" onClick={load} className="ml-2 font-semibold text-violet-300 hover:text-violet-200">もう一度試す</button>
        </p>
      )}

      {ready && shown.length === 0 && (
        <div className="my-10 text-sm text-[#8b949e]">
          <p className="mb-3">条件に合うシリーズがありません。</p>
          <button type="button" onClick={() => change({ query: '', genre: '' })} className="rounded-full bg-violet-600 px-4 py-1.5 font-semibold text-white hover:bg-violet-500">
            条件を解除
          </button>
        </div>
      )}

      {groupByMaker(shown).map((group) => {
        const expanded = open.includes(group.key);
        const count = group.items.length;
        return (
          <section key={group.key} className="mb-6">
            <h2 className="mb-2 text-base font-bold text-[#e6edf3]">
              {group.makerId
                ? <Link href={`/makers/${group.makerId}`} prefetch={false} className="hover:text-violet-400">{group.name}</Link>
                : group.name}
            </h2>
            {/* スマホは横に流す。広い画面は 1 行だけ出し、残りはボタンで開く（リンクは HTML に残る） */}
            <ul className="flex gap-3 overflow-x-auto pb-1 sm:flex-wrap">
              {group.items.map((item, index) => (
                <li key={item.id} className={`w-40 shrink-0 sm:w-[11.5rem] ${expanded ? '' : hiddenClass(index)}`}>
                  <CatalogCard href={`/series/${item.id}`} name={item.name} total={item.total} cover={item.cover} sizes="(max-width: 640px) 160px, 184px" />
                </li>
              ))}
            </ul>
            {!expanded && count > 3 && (
              <button
                type="button"
                onClick={() => change({ open: [...open, group.key] })}
                className={`mt-2 hidden text-sm font-semibold text-violet-300 hover:text-violet-200 sm:block ${count === 4 ? 'lg:hidden' : ''}`}
              >
                残り<span className="lg:hidden">{count - 3}</span><span className="hidden lg:inline">{count - 4}</span>件を表示
              </button>
            )}
          </section>
        );
      })}
      {!filtering && <Pagination basePath="/series" page={page} lastPage={lastPage} />}
    </>
  );
}
