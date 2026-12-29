import Link from 'next/link';
import { pageHref } from '@/lib/videoListing';

// ページ送り（リンクは SSR で出力する）
export default function Pagination({ basePath, page, lastPage }: { basePath: string; page: number; lastPage: number }) {
  if (lastPage <= 1) return null;
  // 先頭と現在の前後だけを出す。深いページほど読み込みが重いため末尾へのリンクは置かない
  const numbers = [...new Set([1, page - 2, page - 1, page, page + 1, page + 2])]
    .filter((n) => n >= 1 && n <= lastPage);
  const linkClass = 'min-w-9 rounded-md border border-[#30363d] px-3 py-1.5 text-center text-[#8b949e] hover:text-violet-400';

  return (
    <nav aria-label="ページ送り" className="mb-10 flex flex-wrap items-center justify-center gap-2 text-sm">
      {page > 1 && (
        <Link href={pageHref(basePath, page - 1)} rel="prev" prefetch={false} className={linkClass}>
          前へ
        </Link>
      )}
      {numbers.map((n, i) => (
        <span key={n} className="flex items-center gap-2">
          {i > 0 && n - numbers[i - 1] > 1 && <span className="text-[#8b949e]">…</span>}
          {n === page ? (
            <span aria-current="page" className="min-w-9 rounded-md bg-violet-600 px-3 py-1.5 text-center font-bold text-white">
              {n}
            </span>
          ) : (
            <Link href={pageHref(basePath, n)} prefetch={false} className={linkClass}>
              {n}
            </Link>
          )}
        </span>
      ))}
      {page < lastPage && (
        <Link href={pageHref(basePath, page + 1)} rel="next" prefetch={false} className={linkClass}>
          次へ
        </Link>
      )}
    </nav>
  );
}
