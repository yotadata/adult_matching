import { Metadata } from 'next';
import { cache, Suspense } from 'react';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import { isUpcomingRelease, resolvePreview } from '@/lib/videoMeta';
import ViewItemTracker from '@/components/ViewItemTracker';
import FanzaLinkButton from '@/components/FanzaLinkButton';
import VideoPreview from '@/components/VideoPreview';
import VideoThumbnail from '@/components/VideoThumbnail';
import RelatedVideos from '@/components/RelatedVideos';
import { getRelatedVideos } from '@/lib/relatedVideos';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';

type Performer = { id: string; name: string };
type Tag = { id: string; name: string };

type VideoDetail = {
  id: string;
  external_id: string;
  title: string;
  description: string | null;
  thumbnail_url: string | null;
  image_urls: string[] | null;
  sample_video_url: string | null;
  source: string | null;
  product_url: string | null;
  affiliate_url: string | null;
  price: number | null;
  product_released_at: string | null;
  director: string | null;
  series: string | null;
  maker: string | null;
  label: string | null;
  delisted_at: string | null;
};

type VideoDetailWithRelations = VideoDetail & {
  video_performers: { performers: Performer | null }[];
  video_tags: { tags: Tag | null }[];
};

// Only memoize within a render. A persistent cache needs separate cost validation.
const getVideo = cache(async (id: string): Promise<VideoDetailWithRelations | null> => {
  const { data, error } = await supabase
    .from('videos')
    .select('id, external_id, title, description, thumbnail_url, image_urls, sample_video_url, source, product_url, affiliate_url, price, product_released_at, director, series, maker, label, delisted_at, video_performers(performers(id, name)), video_tags(tags(id, name))')
    .eq('id', id)
    .maybeSingle();

  // Invalid UUIDs are not valid video URLs. Other database failures must
  // propagate rather than silently turning existing pages into 404s.
  if (error?.code === '22P02') return null;
  if (error) throw new Error(`Failed to load video detail (${error.code})`);
  return data as unknown as VideoDetailWithRelations | null;
});

export async function generateMetadata(
  { params }: { params: Promise<{ id: string }> }
): Promise<Metadata> {
  const { id } = await params;
  const video = await getVideo(id);
  if (!video) return { title: `動画が見つかりません | ${SITE_NAME}` };

  const title = `${video.title} | ${SITE_NAME}`;
  const description = video.description
    ? video.description.slice(0, 120)
    : `${video.title}の詳細・出演者・タグ情報。${SITE_NAME}でお気に入りの作品を見つけよう。`;
  const canonicalUrl = `${SITE_URL}/videos/${id}`;
  const image = video.thumbnail_url ?? `${SITE_URL}/opengraph-image.png`;

  return {
    title,
    description,
    // 配信終了の作品は検索結果に出さない。ページ内のリンクは辿れるようにする
    ...(video.delisted_at && { robots: { index: false, follow: true } }),
    alternates: { canonical: canonicalUrl },
    openGraph: {
      title,
      description,
      url: canonicalUrl,
      siteName: SITE_NAME,
      type: 'website',
      locale: 'ja_JP',
      images: [{ url: image }],
    },
    twitter: { card: 'summary_large_image', title, description, images: [image] },
  };
}

export default async function VideoPage(
  { params }: { params: Promise<{ id: string }> }
) {
  const { id } = await params;
  // 作品本体の取得と並行して始め、表示は Suspense で後から差し込む
  const relatedPromise = getRelatedVideos(supabase, id);
  const video = await getVideo(id);
  if (!video) notFound();

  const performers = video.video_performers.flatMap(r => r.performers ? [r.performers] : []);
  const tags = video.video_tags.flatMap(r => r.tags ? [r.tags] : []);

  const delisted = video.delisted_at != null;
  const affiliateUrl = delisted ? null : video.affiliate_url ?? video.product_url ?? null;
  const canonicalUrl = `${SITE_URL}/videos/${id}`;
  const preview = resolvePreview({
    source: video.source,
    externalId: video.external_id,
    sampleVideoUrl: video.sample_video_url,
  });

  const jsonLd = [
    {
      '@context': 'https://schema.org',
      '@type': 'Product',
      name: video.title,
      description: video.description ?? undefined,
      image: video.thumbnail_url ?? undefined,
      url: canonicalUrl,
      ...(!delisted && video.price != null && {
        offers: {
          '@type': 'Offer',
          price: video.price,
          priceCurrency: 'JPY',
          url: affiliateUrl ?? canonicalUrl,
        },
      }),
    },
    {
      '@context': 'https://schema.org',
      '@type': 'BreadcrumbList',
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'ホーム', item: SITE_URL },
        { '@type': 'ListItem', position: 2, name: video.title, item: canonicalUrl },
      ],
    },
  ];

  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />

      <div className="max-w-4xl mx-auto px-4 py-6 text-[#c9d1d9]">
        {/* パンくず */}
        <nav className="text-xs text-[#656d76] mb-4 flex flex-wrap gap-1">
          <Link href="/" className="hover:text-[#8b949e]">ホーム</Link>
          <span>/</span>
          <span className="text-[#8b949e] line-clamp-1">{video.title}</span>
        </nav>

        {/* 動画プレーヤー */}
        {delisted ? (
          <div role="status" className="mb-6 rounded-lg border border-amber-400/40 bg-amber-100/10 px-4 py-6 text-center">
            <p className="text-base font-bold text-amber-400">この作品は配信終了しました</p>
            <p className="mt-1 text-sm text-[#8b949e]">サンプルの再生と購入はできません。下の関連作品や出演者のページをご覧ください。</p>
          </div>
        ) : (
          <VideoPreview
            key={video.id}
            preview={preview}
            title={video.title}
            source={video.source}
            thumbnailUrl={video.thumbnail_url}
            imageUrls={video.image_urls}
          />
        )}

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-6">
          <div className="sm:col-span-2 space-y-4">
            <h1 className="text-xl font-bold leading-snug">{video.title}</h1>

            {/* メタ情報 */}
            <div className="text-sm text-[#8b949e] space-y-1">
              {video.product_released_at && (
                <div className="flex items-center gap-2">
                  <span>発売日: {new Date(video.product_released_at).toLocaleDateString('ja-JP')}</span>
                  {isUpcomingRelease(video.product_released_at) && (
                    <span className="inline-flex items-center rounded-full bg-amber-100/20 border border-amber-400/40 px-2 py-0.5 text-xs text-amber-400">
                      予約作品
                    </span>
                  )}
                </div>
              )}
              {video.maker && <div>メーカー: {video.maker}</div>}
              {video.label && <div>レーベル: {video.label}</div>}
              {video.series && <div>シリーズ: {video.series}</div>}
              {video.director && <div>監督: {video.director}</div>}
              {!delisted && video.price != null && <div>価格: ¥{Number(video.price).toLocaleString()}</div>}
            </div>

            {/* 説明文 */}
            {video.description && (
              <p className="text-sm text-[#8b949e] whitespace-pre-wrap leading-relaxed">
                {video.description}
              </p>
            )}

            {/* 出演者 */}
            {performers.length > 0 && (
              <div>
                <div className="text-xs text-[#656d76] mb-2">出演者</div>
                <div className="flex flex-wrap gap-2">
                  {performers.map(p => (
                    <Link
                      key={p.id}
                      href={`/performers/${p.id}`}
                      data-nav-placement="video_detail_performers"
                      className="px-3 py-1 rounded-full bg-[#21262d] border border-[#30363d] text-xs text-[#c9d1d9] hover:border-[#8b949e] transition-colors"
                    >
                      {p.name}
                    </Link>
                  ))}
                </div>
              </div>
            )}

            {/* タグ */}
            {tags.length > 0 && (
              <div>
                <div className="text-xs text-[#656d76] mb-2">ジャンル</div>
                <div className="flex flex-wrap gap-2">
                  {tags.map(t => (
                    <Link
                      key={t.id}
                      href={`/tags/${t.id}`}
                      data-nav-placement="video_detail_tags"
                      className="px-3 py-1 rounded-full bg-[#21262d] border border-[#30363d] text-xs text-[#c9d1d9] hover:border-[#8b949e] transition-colors"
                    >
                      {t.name}
                    </Link>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* サイドバー */}
          <div className="space-y-3">
            {video.thumbnail_url && (
              <div className="relative w-full aspect-[16/9] rounded-lg overflow-hidden border border-[#30363d]">
                <VideoThumbnail
                  source={video.source}
                  thumbnailUrl={video.thumbnail_url}
                  imageUrls={video.image_urls}
                  alt={video.title}
                  fill
                  className="object-cover"
                  sizes="(max-width: 640px) 100vw, 300px"
                />
              </div>
            )}
            <ViewItemTracker pageKey={video.id} productUrl={affiliateUrl} />
            {affiliateUrl && (
              <FanzaLinkButton href={affiliateUrl} videoId={video.id} />
            )}
            <Link
              href="/swipe"
              className="block w-full text-center bg-[#21262d] hover:bg-[#30363d] border border-[#30363d] text-[#c9d1d9] font-bold rounded-lg py-3 text-sm transition-colors"
            >
              好みの動画を探す
            </Link>
          </div>
        </div>

        <Suspense fallback={null}>
          <RelatedVideos related={relatedPromise} />
        </Suspense>
      </div>
    </>
  );
}
