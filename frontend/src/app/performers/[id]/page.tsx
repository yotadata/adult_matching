import { Metadata } from 'next';
import Link from 'next/link';
import { notFound, permanentRedirect } from 'next/navigation';
import { cache, Suspense } from 'react';
import { PerformerRecirculation, PerformerSummary } from '@/components/PerformerDiscovery';
import VideoListing from '@/components/VideoListing';
import { getPerformerDiscovery } from '@/lib/performerDiscovery';
import { supabase } from '@/lib/supabase';
import { PAGE_SIZE, getVideoPage, lastPageOf, pageHref, parsePage } from '@/lib/videoListing';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';

type Performer = { id: string; name: string; merged_into: string | null; total: number };

// generateMetadata とページ本体で同じ結果を使う
const getPerformer = cache(async (id: string): Promise<Performer | null> => {
  const [performer, videos] = await Promise.all([
    supabase.from('performers').select('id, name, merged_into').eq('id', id).maybeSingle(),
    supabase.from('performer_video_order').select('video_id', { count: 'exact', head: true }).eq('performer_id', id),
  ]);
  // 22P02: UUID ではない ID
  if (performer.error?.code === '22P02' || (!performer.error && !performer.data)) return null;
  if (performer.error || videos.error) {
    throw new Error(`performer query failed: ${performer.error?.message ?? videos.error?.message}`);
  }
  return { ...performer.data!, total: videos.count ?? 0 };
});

type Props = {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ page?: string | string[] }>;
};

export async function generateMetadata({ params, searchParams }: Props): Promise<Metadata> {
  const { id } = await params;
  const page = parsePage((await searchParams).page);
  const performer = await getPerformer(id);
  if (!performer || page === null || page > lastPageOf(performer.total)) return { title: { absolute: `女優が見つかりません | ${SITE_NAME}` } };

  const title = `${performer.name} の出演AV動画一覧${page > 1 ? `（${page}ページ目）` : ''} | ${SITE_NAME}`;
  const description = `${performer.name}の出演アダルト動画一覧。最新作から人気作まで、${SITE_NAME}で${performer.name}の作品をまとめてチェックできます。`;
  const canonicalUrl = `${SITE_URL}${pageHref(`/performers/${id}`, page)}`;

  return {
    title: { absolute: title },
    description,
    // 作品が無い人は、名前しか情報が無いので索引させない（公開リストなどから参照されうるので 404 にはしない）
    ...(performer.total === 0 && { robots: { index: false, follow: true } }),
    alternates: { canonical: canonicalUrl },
    openGraph: {
      title,
      description,
      url: canonicalUrl,
      siteName: SITE_NAME,
      type: 'website',
      locale: 'ja_JP',
    },
    twitter: { card: 'summary', title, description },
  };
}

export default async function PerformerPage({ params, searchParams }: Props) {
  const { id } = await params;
  const rawPage = (await searchParams).page;
  const page = parsePage(rawPage);
  const basePath = `/performers/${id}`;
  if (page === null) notFound();

  const performer = await getPerformer(id);
  if (!performer) notFound();
  // 統合した人の旧 URL は統合先へ送る
  if (performer.merged_into) permanentRedirect(`/performers/${performer.merged_into}`);
  if (rawPage !== undefined && page === 1) permanentRedirect(basePath);

  const { total } = performer;
  const lastPage = lastPageOf(total);
  if (page > lastPage) notFound();

  // 回遊枠は 1 ページ目だけ。一覧の取得と並行して始め、Suspense で後から差し込む
  const discovery = page === 1 && total > 0 ? getPerformerDiscovery(supabase, id) : null;
  const videos = total > 0 ? await getVideoPage('performer', id, page) : [];
  // 件数があるのに一覧が空なら集計の不整合。空のページを 200 で返さない
  if (total > 0 && videos.length === 0) throw new Error('performer listing is inconsistent with its count');
  const performerUrl = `${SITE_URL}${basePath}`;
  const pageUrl = `${SITE_URL}${pageHref(basePath, page)}`;

  const jsonLd = [
    {
      '@context': 'https://schema.org',
      '@type': 'CollectionPage',
      name: `${performer.name} 出演動画一覧`,
      description: `${performer.name}の出演動画一覧`,
      url: pageUrl,
      ...(videos.length > 0 && {
        mainEntity: {
          '@type': 'ItemList',
          itemListElement: videos.slice(0, 10).map((v, i) => ({
            '@type': 'ListItem',
            position: (page - 1) * PAGE_SIZE + i + 1,
            url: `${SITE_URL}/videos/${v.id}`,
            name: v.title,
          })),
        },
      }),
    },
    {
      '@context': 'https://schema.org',
      '@type': 'BreadcrumbList',
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'ホーム', item: SITE_URL },
        { '@type': 'ListItem', position: 2, name: performer.name, item: performerUrl },
      ],
    },
  ];

  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />

      <div className="max-w-5xl mx-auto px-4 py-6">
        {/* パンくず */}
        <nav className="text-xs text-[#8b949e] mb-4 flex flex-wrap gap-1">
          <Link href="/" className="hover:text-[#8b949e]">ホーム</Link>
          <span>/</span>
          <span className="text-[#8b949e]">{performer.name}</span>
        </nav>

        <div className="mb-6">
          <h1 className="text-xl font-bold text-[#e6edf3] mb-1">
            {performer.name} の出演動画
          </h1>
          <p className="text-sm text-[#8b949e]">
            全 {total.toLocaleString()} 作品
            {lastPage > 1 && `（発売日の新しい順・${page.toLocaleString()} / ${lastPage.toLocaleString()} ページ）`}
          </p>
          {discovery && (
            <Suspense fallback={null}>
              <PerformerSummary discovery={discovery} />
            </Suspense>
          )}
        </div>

        {total > 0 ? (
          <VideoListing videos={videos} basePath={basePath} page={page} lastPage={lastPage} />
        ) : (
          <p className="my-10 text-sm text-[#8b949e]">
            現在、掲載している作品はありません。
            <Link href="/performers" className="ml-2 text-violet-400 hover:underline">女優一覧を見る</Link>
          </p>
        )}

        {discovery && (
          <Suspense fallback={null}>
            <PerformerRecirculation discovery={discovery} name={performer.name} />
          </Suspense>
        )}

        <div className="py-6 border-t border-[#30363d] text-center space-y-2">
          <p className="text-sm text-[#8b949e]">
            スワイプするだけで、あなた好みの作品を AI が発掘します
          </p>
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
