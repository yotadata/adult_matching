import { Metadata } from 'next';
import PerformerCard, { type PerformerCardData } from '@/components/PerformerCard';
import Link from 'next/link';
import { notFound, permanentRedirect } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import { parsePage } from '@/lib/videoListing';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';
const PAGE_SIZE = 60;

// 並び順は listed_performers.row_order と対応する（1 = ア行）
const ROW_LABELS = ['ア','カ','サ','タ','ナ','ハ','マ','ヤ','ラ','ワ','他'];

// DB の kana_normalize と同じ寄せ方。LIKE の特殊文字は検索語として扱わない
function toSearchKey(q: string): string {
  return q
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[ァ-ヶ]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60))
    .replace(/[\s%_*\\]/g, '');
}

function listHref(params: { page?: number; row?: string | null; q?: string }): string {
  const sp = new URLSearchParams();
  if (params.q) sp.set('q', params.q);
  if (params.row) sp.set('row', params.row);
  if (params.page && params.page > 1) sp.set('page', String(params.page));
  const qs = sp.toString();
  return qs ? `/performers?${qs}` : '/performers';
}

type SearchParams = Promise<{ page?: string | string[]; row?: string | string[]; q?: string | string[] }>;

/** URL の指定を解釈する。不正なページ番号と存在しない行は null */
async function parseParams(searchParams: SearchParams) {
  const { page: rawPage, row: rawRow, q: rawQ } = await searchParams;
  const q = typeof rawQ === 'string' ? rawQ.trim().slice(0, 50) : '';
  const page = parsePage(rawPage);
  // 検索中は行の指定を使わない
  const row = q || rawRow === undefined ? null : rawRow;
  if (page === null || (row !== null && (typeof row !== 'string' || !ROW_LABELS.includes(row)))) return null;
  return { q, page, row: row as string | null, rawPage };
}

export async function generateMetadata({ searchParams }: { searchParams: SearchParams }): Promise<Metadata> {
  const params = await parseParams(searchParams);
  if (!params) return { title: { absolute: `ページが見つかりません | ${SITE_NAME}` } };
  const { q, page, row } = params;

  const suffix = `${row ? `（${row}行）` : ''}${page > 1 ? `（${page}ページ目）` : ''}`;
  const title = `AV女優一覧${suffix} | ${SITE_NAME}`;
  const description = `7,000人以上のAV女優一覧。波多野結衣・葵つかさ・三上悠亜など人気女優の出演作品を${SITE_NAME}でまとめてチェックできます。`;
  // 行とページ送りは固定の区分なので、それぞれを正規の URL にする。検索結果は索引させない
  const url = `${SITE_URL}${q ? '/performers' : listHref({ row, page })}`;

  return {
    title: { absolute: title },
    description,
    ...(q ? { robots: { index: false, follow: true } } : { alternates: { canonical: url } }),
    openGraph: { title, description, url, siteName: SITE_NAME, type: 'website', locale: 'ja_JP' },
  };
}

// 出演作品数は一覧では数えない。行ごとの集計は anon の statement timeout（3 秒）を超え、一覧が 0 人になる
async function getPerformers(page: number, row: string | null, q: string): Promise<{ performers: { id: string; name: string }[]; total: number }> {
  const from = (page - 1) * PAGE_SIZE;
  const to = from + PAGE_SIZE - 1;

  let query = supabase.from('listed_performers').select('id, name', { count: 'exact' });

  // 絞り込みはページ分割の前に DB 側で掛ける
  if (q) {
    const key = toSearchKey(q);
    if (!key) return { performers: [], total: 0 };
    query = query.like('search_key', `%${key}%`);
  } else if (row && ROW_LABELS.includes(row)) {
    query = query.eq('row_order', ROW_LABELS.indexOf(row) + 1);
  }

  const { data, error, count, status } = await query
    .order('row_order')
    .order('sort_key')
    .order('name')
    .order('id')
    .range(from, to);

  // 範囲外のページは空で返す。それ以外の失敗は「0 人」のページとして出さずにエラーにする
  if (status === 416) return { performers: [], total: 0 };
  if (error) throw new Error(`Failed to load performers (${error.code})`);

  return { performers: data ?? [], total: count ?? 0 };
}

// 顔写真は一覧とは別に取る。取れなくても名前の一覧は出す
async function getImages(ids: string[]): Promise<Map<string, string>> {
  if (ids.length === 0) return new Map();
  const { data } = await supabase.from('performers').select('id, image_url').in('id', ids).not('image_url', 'is', null);
  return new Map((data ?? []).map((p) => [p.id as string, p.image_url as string]));
}

export default async function PerformersPage({ searchParams }: { searchParams: SearchParams }) {
  const params = await parseParams(searchParams);
  if (!params) notFound();
  const { q, page, row: activeRow, rawPage } = params;
  if (rawPage !== undefined && page === 1) permanentRedirect(listHref({ row: activeRow, q }));

  const { performers, total } = await getPerformers(page, activeRow, q);
  // 範囲外のページは 404
  if (page > 1 && performers.length === 0) notFound();
  const totalPages = Math.ceil(total / PAGE_SIZE);
  // 人気の女優は、絞り込んでいない最初のページにだけ出す
  const showPopular = !q && !activeRow && page === 1;
  const [images, popularResult] = await Promise.all([
    getImages(performers.map((p) => p.id)),
    showPopular ? supabase.rpc('get_popular_performers', { p_limit: 16 }) : null,
  ]);
  const popular = (popularResult?.data ?? []) as PerformerCardData[];

  const jsonLd = {
    '@context': 'https://schema.org',
    '@type': 'CollectionPage',
    name: 'AV女優一覧',
    description: '7,000人以上のAV女優の出演作品一覧',
    url: `${SITE_URL}${q ? '/performers' : listHref({ row: activeRow, page })}`,
  };

  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />

      <div className="px-4 py-4">
        {/* パンくず */}
        <nav className="text-xs text-[#8b949e] mb-4 flex flex-wrap gap-1">
          <Link href="/" className="hover:text-[#8b949e]">ホーム</Link>
          <span>/</span>
          <span className="text-[#8b949e]">AV女優一覧</span>
        </nav>

        <div className="mb-6">
          <h1 className="text-xl font-bold text-[#e6edf3] mb-1">AV女優一覧</h1>
          <p className="text-sm text-[#8b949e]">
            {q ? `「${q}」の検索結果 ` : '全 '}{total.toLocaleString()} 人
          </p>
        </div>

        {popular.length > 0 && (
          <section className="mb-8">
            <h2 className="mb-3 text-base font-bold text-[#e6edf3]">人気の女優</h2>
            <div className="grid grid-cols-3 gap-1 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8">
              {popular.map((p) => (
                <PerformerCard key={p.id} performer={p} placement="performers_popular" />
              ))}
            </div>
          </section>
        )}

        {popular.length > 0 && <h2 className="mb-3 text-base font-bold text-[#e6edf3]">名前から探す</h2>}

        {/* 名前検索 */}
        <form action="/performers" role="search" className="flex gap-2 mb-4 max-w-md">
          <input
            key={q}
            type="search"
            name="q"
            defaultValue={q}
            maxLength={50}
            aria-label="女優名で検索"
            placeholder="女優名・読みで検索"
            className="flex-1 min-w-0 rounded-lg bg-[#161b22] border border-[#30363d] px-3 py-2 text-base sm:text-sm text-[#e6edf3] placeholder:text-[#656d76] focus:outline-none focus:border-violet-500"
          />
          <button type="submit" className="rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-sm font-semibold px-4">
            検索
          </button>
        </form>

        {/* 50音インデックス */}
        <div className="flex flex-wrap gap-1.5 mb-6">
          <Link
            href="/performers"
            className={`px-3 py-1 rounded-full text-xs font-semibold transition-colors ${!activeRow && !q ? 'bg-violet-600 text-white' : 'bg-[#21262d] text-[#8b949e] hover:text-[#e6edf3]'}`}
          >
            全て
          </Link>
          {ROW_LABELS.map((r) => (
            <Link
              key={r}
              href={listHref({ row: r })}
              className={`px-3 py-1 rounded-full text-xs font-semibold transition-colors ${activeRow === r ? 'bg-violet-600 text-white' : 'bg-[#21262d] text-[#8b949e] hover:text-[#e6edf3]'}`}
            >
              {r}行
            </Link>
          ))}
        </div>

        {/* 女優一覧 */}
        {performers.length > 0 ? (
          <div className="grid grid-cols-3 gap-1 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8 mb-8">
            {performers.map((p) => (
              <PerformerCard key={p.id} performer={{ ...p, image_url: images.get(p.id) ?? null }} placement="performers_index" />
            ))}
          </div>
        ) : (
          <p className="text-sm text-[#8b949e] my-10">女優が見つかりませんでした。</p>
        )}

        {/* ページネーション */}
        {totalPages > 1 && (
          <div className="flex items-center justify-center gap-2 flex-wrap mb-8">
            {page > 1 && (
              <Link
                href={listHref({ page: page - 1, row: activeRow, q })}
                className="px-4 py-2 rounded-lg bg-[#21262d] text-[#8b949e] hover:text-[#e6edf3] text-sm transition-colors"
              >
                ← 前へ
              </Link>
            )}
            <span className="text-sm text-[#8b949e]">{page} / {totalPages}</span>
            {page < totalPages && (
              <Link
                href={listHref({ page: page + 1, row: activeRow, q })}
                className="px-4 py-2 rounded-lg bg-[#21262d] text-[#8b949e] hover:text-[#e6edf3] text-sm transition-colors"
              >
                次へ →
              </Link>
            )}
          </div>
        )}

        <div className="py-8 border-t border-[#30363d] text-center space-y-2">
          <p className="text-sm text-[#8b949e]">スワイプするだけで、あなた好みの作品を AI が発掘します</p>
          <Link
            href="/swipe"
            className="inline-block bg-violet-600 hover:bg-violet-500 text-white font-bold rounded-full px-8 py-3 text-sm transition-colors"
          >
            無料で試してみる
          </Link>
        </div>
      </div>
    </>
  );
}
