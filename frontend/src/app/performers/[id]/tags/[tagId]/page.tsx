import { Metadata } from 'next';
import { cache } from 'react';
import Link from 'next/link';
import { notFound, permanentRedirect } from 'next/navigation';
import LinkChips from '@/components/LinkChips';
import VideoListing from '@/components/VideoListing';
import { releasePeriod } from '@/lib/catalog';
import { performerNames } from '@/lib/performerMeta';
import { getPerformerGenres, getPerformerTagPage, getTagPerformers, getVideosByIds, performerTagPath } from '@/lib/performerTags';
import { supabase } from '@/lib/supabase';
import { PAGE_SIZE, lastPageOf, pageHref, parsePage } from '@/lib/videoListing';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';

type Props = { params: Promise<{ id: string; tagId: string }>; searchParams: Promise<{ page?: string | string[] }> };

// generateMetadata とページ本体で同じ結果を使う
const getNames = cache(async (id: string, tagId: string) => {
  const [performer, tag] = await Promise.all([
    supabase.from('performers').select('name, merged_into').eq('id', id).maybeSingle(),
    supabase.from('tags').select('name').eq('id', tagId).maybeSingle(),
  ]);
  // 22P02: UUID ではない ID
  if (performer.error?.code === '22P02' || tag.error?.code === '22P02') return null;
  if (performer.error || tag.error) throw new Error(`performer tag query failed: ${performer.error?.message ?? tag.error?.message}`);
  if (!performer.data || !tag.data) return null;
  return {
    performer: performerNames(performer.data.name).main,
    mergedInto: performer.data.merged_into as string | null,
    tag: tag.data.name as string,
  };
});
const getListing = cache(getPerformerTagPage);
// VR や画質などのタグは、この一覧に含まれないので 404 にする
const getGenres = cache(getPerformerGenres);

async function load({ params, searchParams }: Props) {
  const { id, tagId } = await params;
  const rawPage = (await searchParams).page;
  const page = parsePage(rawPage);
  const names = page === null ? null : await getNames(id, tagId);
  if (page === null || !names) return null;
  return { id, tagId, rawPage, page, names };
}

const heading = (performer: string, tag: string) => `${performer}の「${tag}」作品一覧`;

export async function generateMetadata(props: Props): Promise<Metadata> {
  const found = await load(props);
  const notFoundTitle = { title: { absolute: `ページが見つかりません | ${SITE_NAME}` } };
  if (!found || found.names.mergedInto) return notFoundTitle;
  const { id, tagId, page, names } = found;
  const listing = await getListing(id, tagId, page);
  if (listing.total === 0 || page > lastPageOf(listing.total)) return notFoundTitle;

  const period = releasePeriod({ firstReleased: listing.first_released, latestReleased: listing.latest_released });
  const total = listing.total.toLocaleString();
  const title = `${heading(names.performer, names.tag)}（${total}作品）${page > 1 ? `（${page}ページ目）` : ''} | ${SITE_NAME}`;
  const description = `${names.performer}の出演作のうち「${names.tag}」の作品一覧。${SITE_NAME}の収録は${total}作品${period ? `（${period}）` : ''}で、発売日の新しい順に見られます。`;
  const url = `${SITE_URL}${pageHref(performerTagPath(id, tagId), page)}`;
  return {
    title: { absolute: title },
    description,
    alternates: { canonical: url },
    // 作品が少ないもの、女優ページとほぼ同じもの、2 ページ目以降は索引させない
    ...((!listing.indexable || page > 1) && { robots: { index: false, follow: true } }),
    openGraph: { title, description, url, siteName: SITE_NAME, type: 'website', locale: 'ja_JP' },
    twitter: { card: 'summary', title, description },
  };
}

export default async function PerformerTagPage(props: Props) {
  const found = await load(props);
  if (!found) notFound();
  const { id, tagId, rawPage, page, names } = found;
  if (names.mergedInto) permanentRedirect(performerTagPath(names.mergedInto, tagId));
  const basePath = performerTagPath(id, tagId);
  if (rawPage !== undefined && page === 1) permanentRedirect(basePath);

  const [listing, genres] = await Promise.all([getListing(id, tagId, page), getGenres(id)]);
  const lastPage = lastPageOf(listing.total);
  if (listing.total === 0 || page > lastPage) notFound();
  const [videos, others] = await Promise.all([getVideosByIds(listing.video_ids), getTagPerformers(tagId, id)]);
  // 件数があるのに一覧が空なら不整合。空のページを 200 で返さない
  if (videos.length === 0) throw new Error('performer tag listing is inconsistent with its count');

  const period = releasePeriod({ firstReleased: listing.first_released, latestReleased: listing.latest_released });
  const performerPath = `/performers/${id}`;
  const jsonLd = [
    {
      '@context': 'https://schema.org', '@type': 'CollectionPage', name: heading(names.performer, names.tag),
      url: `${SITE_URL}${pageHref(basePath, page)}`,
      mainEntity: {
        '@type': 'ItemList',
        itemListElement: videos.slice(0, 10).map((v, i) => ({
          '@type': 'ListItem', position: (page - 1) * PAGE_SIZE + i + 1, url: `${SITE_URL}/videos/${v.id}`, name: v.title,
        })),
      },
    },
    {
      '@context': 'https://schema.org', '@type': 'BreadcrumbList',
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'ホーム', item: SITE_URL },
        { '@type': 'ListItem', position: 2, name: names.performer, item: `${SITE_URL}${performerPath}` },
        { '@type': 'ListItem', position: 3, name: names.tag, item: `${SITE_URL}${basePath}` },
      ],
    },
  ];

  return (
    <>
      {/* 名前は外部の値なので、script を閉じられないようにする */}
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd).replace(/</g, '\\u003c') }} />
      <div className="max-w-5xl mx-auto px-4 py-6">
        <nav className="text-xs text-[#8b949e] mb-4 flex flex-wrap gap-1">
          <Link href="/">ホーム</Link>
          <span>/</span>
          <Link href={performerPath} prefetch={false}>{names.performer}</Link>
          <span>/</span>
          <span>{names.tag}</span>
        </nav>

        <h1 className="text-xl font-bold text-[#e6edf3] mb-1">{heading(names.performer, names.tag)}</h1>
        <p className="text-sm text-[#8b949e] mb-4">
          当サイトの収録 {listing.total.toLocaleString()} 作品
          {period && `（${period}）`}
        </p>

        <LinkChips label="この中で多いシリーズ" items={listing.series.map((s) => ({ href: `/series/${s.id}`, name: `${s.name}（${s.count}）` }))} />
        <LinkChips label="この中の共演者" items={listing.costars.map((p) => ({ href: `/performers/${p.id}`, name: `${p.name}（${p.count}）` }))} />

        <div className="mt-4">
          <VideoListing videos={videos} basePath={basePath} page={page} lastPage={lastPage} />
        </div>

        <LinkChips label={`${names.performer}のほかのジャンル`} items={genres.filter((g) => g.tag_id !== tagId).slice(0, 12)
          .map((g) => ({ href: performerTagPath(id, g.tag_id), name: `${g.name}（${g.video_count}）`, nofollow: !g.indexable }))} />
        <LinkChips label={`「${names.tag}」の作品が多い女優`} items={others.map((p) => ({ href: performerTagPath(p.id, tagId), name: p.name }))} />
        <LinkChips label="一覧" items={[
          { href: performerPath, name: `${names.performer}の全作品` },
          { href: `/tags/${tagId}`, name: `「${names.tag}」の全作品` },
        ]} />
      </div>
    </>
  );
}
