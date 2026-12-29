import { Metadata } from 'next';
import Link from 'next/link';
import { notFound, permanentRedirect } from 'next/navigation';
import { cache } from 'react';
import LinkChips from '@/components/LinkChips';
import VideoListing from '@/components/VideoListing';
import { performerTagPath, getTagPerformers } from '@/lib/performerTags';
import { supabase } from '@/lib/supabase';
import { PAGE_SIZE, getVideoPage, lastPageOf, pageHref, parsePage } from '@/lib/videoListing';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';

type Tag = { id: string; name: string; total: number };

// generateMetadata とページ本体で同じ結果を使う
const getTag = cache(async (id: string): Promise<Tag | null> => {
  const { data, error } = await supabase
    .from('tags')
    .select('id, name, tag_video_totals(video_count)')
    .eq('id', id)
    .maybeSingle();
  // 22P02: UUID ではない ID
  if (error?.code === '22P02' || (!error && !data)) return null;
  if (error) throw new Error(`tag query failed: ${error.message}`);
  const row = data as unknown as { id: string; name: string; tag_video_totals: { video_count: number } | null };
  const total = row.tag_video_totals?.video_count ?? 0;
  if (total > 0) return { id: row.id, name: row.name, total };

  // 作品が無いジャンルは名前しか情報が無いので 404。ただし集計漏れを 404 にしないよう一覧側も確かめる
  const listed = await supabase.from('tag_video_order').select('video_id').eq('tag_id', id).limit(1);
  if (listed.error) throw new Error(`tag_video_order query failed: ${listed.error.message}`);
  if (listed.data.length > 0) throw new Error('tag_video_totals is inconsistent with tag_video_order');
  return null;
});

type Props = {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ page?: string | string[] }>;
};

export async function generateMetadata({ params, searchParams }: Props): Promise<Metadata> {
  const { id } = await params;
  const page = parsePage((await searchParams).page);
  const tag = await getTag(id);
  if (!tag || page === null || page > lastPageOf(tag.total)) return { title: { absolute: `ジャンルが見つかりません | ${SITE_NAME}` } };

  const title = `${tag.name} のAV動画一覧${page > 1 ? `（${page}ページ目）` : ''} | ${SITE_NAME}`;
  const description = `「${tag.name}」ジャンルのアダルト動画一覧。最新作から人気作まで、${SITE_NAME}で${tag.name}の作品をまとめてチェックできます。`;
  const canonicalUrl = `${SITE_URL}${pageHref(`/tags/${id}`, page)}`;

  return {
    title: { absolute: title },
    description,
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

export default async function TagPage({ params, searchParams }: Props) {
  const { id } = await params;
  const rawPage = (await searchParams).page;
  const page = parsePage(rawPage);
  const basePath = `/tags/${id}`;
  if (page === null) notFound();
  if (rawPage !== undefined && page === 1) permanentRedirect(basePath);

  const tag = await getTag(id);
  if (!tag) notFound();

  const { total } = tag;
  const lastPage = lastPageOf(total);
  if (page > lastPage) notFound();

  const [videos, performers] = await Promise.all([
    getVideoPage('tag', id, page),
    page === 1 ? getTagPerformers(id) : [],
  ]);
  // 件数があるのに一覧が空なら集計の不整合。空のページを 200 で返さない
  if (videos.length === 0) throw new Error('tag listing is inconsistent with its count');
  const tagUrl = `${SITE_URL}${basePath}`;
  const pageUrl = `${SITE_URL}${pageHref(basePath, page)}`;

  const jsonLd = [
    {
      '@context': 'https://schema.org',
      '@type': 'CollectionPage',
      name: `${tag.name} 動画一覧`,
      description: `「${tag.name}」ジャンルの動画一覧`,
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
        { '@type': 'ListItem', position: 2, name: 'ジャンル一覧', item: `${SITE_URL}/tags` },
        { '@type': 'ListItem', position: 3, name: tag.name, item: tagUrl },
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
          <Link href="/tags" className="hover:text-[#8b949e]">ジャンル一覧</Link>
          <span>/</span>
          <span className="text-[#8b949e]">{tag.name}</span>
        </nav>

        <div className="mb-6">
          <h1 className="text-xl font-bold text-[#e6edf3] mb-1">
            {tag.name} の動画一覧
          </h1>
          <p className="text-sm text-[#8b949e]">
            全 {total.toLocaleString()} 作品
            {lastPage > 1 && `（発売日の新しい順・${page.toLocaleString()} / ${lastPage.toLocaleString()} ページ）`}
          </p>
        </div>

        {performers.length > 0 && (
          <section className="mb-6">
            {/* 元の表は、そのジャンルが出演作の 8 割以上を占める女優を含まない。多い順とは書かない */}
            <p className="mb-3 text-sm leading-relaxed text-[#8b949e]">
              当サイトに収録している「{tag.name}」の作品は{total.toLocaleString()}本です。
              このジャンルの作品がある女優には、{performers.slice(0, 3).map((p) => p.name).join('、')}などがいます。
            </p>
            <LinkChips label={`「${tag.name}」の作品がある女優`} items={performers.map((p) => ({ href: performerTagPath(p.id, id), name: p.name }))} />
          </section>
        )}

        <VideoListing videos={videos} basePath={basePath} page={page} lastPage={lastPage} />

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
