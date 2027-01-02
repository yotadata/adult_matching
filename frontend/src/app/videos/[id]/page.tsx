import { Metadata } from 'next';
import { cache, Suspense } from 'react';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import { isUpcomingRelease, isVrContent, resolvePreview, priceDisplay } from '@/lib/videoMeta';
import ViewItemTracker from '@/components/ViewItemTracker';
import WatchFullCta from '@/components/WatchFullCta';
import VideoPreview from '@/components/VideoPreview';
import RelatedVideos from '@/components/RelatedVideos';
import VideoFacts from '@/components/VideoFacts';
import { durationLabel } from '@/lib/pageFacts';
import { getRelatedVideos } from '@/lib/relatedVideos';
import { getCatalogLinks } from '@/lib/catalog';
import { productCodeFor, productCodeText, showsProductCode, titleWithCode } from '@/lib/productCode';
import { breadcrumbParent, hasValue, searchablePreview, titleWithContext, videoDescription, videoObjectJsonLd, withVideoLead } from '@/lib/videoSeo';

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
  duration_seconds: number | null;
  director: string | null;
  series: string | null;
  maker: string | null;
  label: string | null;
  maker_code: string | null;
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
    .select('id, external_id, title, description, thumbnail_url, image_urls, sample_video_url, source, product_url, affiliate_url, price, product_released_at, duration_seconds, director, series, maker, label, maker_code, delisted_at, video_performers(performers(id, name)), video_tags(tags(id, name))')
    .eq('id', id)
    .maybeSingle();

  // Invalid UUIDs are not valid video URLs. Other database failures must
  // propagate rather than silently turning existing pages into 404s.
  if (error?.code === '22P02') return null;
  if (error) throw new Error(`Failed to load video detail (${error.code})`);
  return data as unknown as VideoDetailWithRelations | null;
});

// 作品本体の取得に混ぜない。読めないときは、品番なしで表示する（MGS は品番欄の値を出す）
const getProductCode = cache(async (id: string): Promise<string | null> => {
  if (!showsProductCode(id)) return null;
  const { data, error } = await supabase.rpc('video_display_code', { p_video_id: id });
  if (error) {
    // 無効な UUID は作品の取得側で 404 にする
    if (error.code !== '22P02') console.error(`Failed to load product code (${error.code})`);
    return null;
  }
  return data as string | null;
});

function previewForSearch(video: VideoDetailWithRelations) {
  const preview = resolvePreview({
    source: video.source,
    externalId: video.external_id,
    sampleVideoUrl: video.sample_video_url,
  });
  const vr = isVrContent(video.video_tags.flatMap(r => r.tags ? [r.tags] : []));
  return searchablePreview(preview, video.delisted_at != null, vr);
}

export async function generateMetadata(
  { params }: { params: Promise<{ id: string }> }
): Promise<Metadata> {
  const { id } = await params;
  const [video, read] = await Promise.all([getVideo(id), getProductCode(id)]);
  if (!video) return { title: { absolute: `動画が見つかりません | ${SITE_NAME}` } };
  const found = productCodeFor(video, read);
  const code = found?.code ?? null;
  const codeText = found && productCodeText(found);

  const performers = video.video_performers.flatMap(r => r.performers ? [r.performers.name] : []);

  const title = `${titleWithCode(titleWithContext(video.title, performers, video.maker), code)} | ${SITE_NAME}`;
  const hasVideo = previewForSearch(video) !== null;
  const description = video.description
    ? (hasVideo
      ? withVideoLead(`${codeText ? `品番: ${codeText}。` : ''}${video.description}`, performers)
      : `${codeText ? `品番: ${codeText}。` : ''}${video.description}`.slice(0, 120))
    : videoDescription({
      hasVideo,
      title: video.title,
      code: codeText,
      performers,
      maker: video.maker,
      releasedAt: video.product_released_at,
      durationSeconds: video.duration_seconds,
    });
  const canonicalUrl = `${SITE_URL}/videos/${id}`;
  const image = video.thumbnail_url ?? `${SITE_URL}/opengraph-image.png`;

  return {
    title: { absolute: title },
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
  const [video, read, catalogLinks] = await Promise.all([getVideo(id), getProductCode(id), getCatalogLinks(id)]);
  if (!video) notFound();
  const metaLinks: Record<string, string | undefined> = { メーカー: catalogLinks.maker?.href, シリーズ: catalogLinks.series?.href };
  const found = productCodeFor(video, read);

  const performers = video.video_performers.flatMap(r => r.performers ? [r.performers] : []);
  const tags = video.video_tags.flatMap(r => r.tags ? [r.tags] : []);

  const delisted = video.delisted_at != null;
  const affiliateUrl = delisted ? null : video.affiliate_url ?? video.product_url ?? null;
  const canonicalUrl = `${SITE_URL}/videos/${id}`;
  const price = !delisted && video.price != null ? priceDisplay(video.price, video.source, '¥') : null;
  // 「----」のような空欄の代わりの値は出さない
  const meta = ([
    ['品番', found?.code ?? null],
    ['MGS品番', found?.mgsCode ?? null],
    ['メーカー', video.maker],
    ['レーベル', video.label],
    ['シリーズ', video.series],
    ['監督', video.director],
    ['収録時間', durationLabel(video.duration_seconds)],
    [price?.label ?? '価格', price?.value ?? null],
  ] as const).filter(([, value]) => hasValue(value));
  const parent = breadcrumbParent(performers, catalogLinks.maker);
  const preview = resolvePreview({
    source: video.source,
    externalId: video.external_id,
    sampleVideoUrl: video.sample_video_url,
  });

  const videoJsonLd = videoObjectJsonLd({
    title: video.title,
    description: video.description,
    source: video.source,
    thumbnailUrl: video.thumbnail_url,
    releasedAt: video.product_released_at,
    preview: previewForSearch(video),
  });

  const jsonLd = [
    ...(videoJsonLd ? [videoJsonLd] : []),
    {
      '@context': 'https://schema.org',
      '@type': 'BreadcrumbList',
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'ホーム', item: SITE_URL },
        ...(parent ? [{ '@type': 'ListItem', position: 2, name: parent.name, item: `${SITE_URL}${parent.href}` }] : []),
        { '@type': 'ListItem', position: parent ? 3 : 2, name: video.title, item: canonicalUrl },
      ],
    },
  ];

  return (
    <>
      <script
        type="application/ld+json"
        // 名前は外部の値なので、script を閉じられないようにする
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd).replace(/</g, '\\u003c') }}
      />

      <div className="max-w-2xl mx-auto px-4 pt-4 pb-28 text-[#c9d1d9]">
        {/* パンくず */}
        <nav className="text-xs text-[#8b949e] mb-4 flex flex-wrap gap-1">
          <Link href="/" className="hover:text-[#8b949e]">ホーム</Link>
          <span>/</span>
          {parent && (
            <>
              <Link href={parent.href} prefetch={false} className="hover:text-violet-400">{parent.name}</Link>
              <span>/</span>
            </>
          )}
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

        {/* サンプルを見た勢いのまま押せるように、間に何も挟まない */}
        <ViewItemTracker pageKey={video.id} productUrl={affiliateUrl} />
        {affiliateUrl && <WatchFullCta key={video.id} href={affiliateUrl} videoId={video.id} />}

        <h1 className="mt-4 text-base font-bold leading-snug">{video.title}</h1>

        {/* 出演者 */}
        {performers.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {performers.map(p => (
              <Link
                key={p.id}
                href={`/performers/${p.id}`}
                data-nav-placement="video_detail_performers"
                className="px-3 py-1.5 rounded-full bg-[#21262d] border border-[#30363d] text-sm text-[#c9d1d9] hover:border-[#8b949e] transition-colors"
              >
                {p.name}
              </Link>
            ))}
          </div>
        )}

        {/* シリーズ・メーカー */}
        {(catalogLinks.series || catalogLinks.maker) && (
          <div className="mt-3 flex flex-wrap gap-2">
            {([['シリーズ', catalogLinks.series], ['メーカー', catalogLinks.maker]] as const).map(([label, link]) => link && (
              <Link
                key={label}
                href={link.href}
                prefetch={false}
                data-nav-placement="video_detail_catalog"
                className="px-3 py-1.5 rounded-full border border-violet-400/40 bg-violet-500/10 text-sm text-violet-300 hover:border-violet-400 transition-colors"
              >
                {label}: {link.name}
              </Link>
            ))}
          </div>
        )}

        <Suspense fallback={null}>
          <RelatedVideos
            related={relatedPromise}
            context={{ videoId: video.id, title: video.title, performers, tags, series: catalogLinks.series, maker: catalogLinks.maker }}
          />
        </Suspense>

        {/* 作品情報。価格はここに小さく出す */}
        <section className="mt-10 border-t border-[#21262d] pt-6 space-y-4">
          <Suspense fallback={null}>
            <VideoFacts context={{
              videoId: video.id, performers, tags, maker: video.maker, releasedAt: video.product_released_at,
              durationSeconds: video.duration_seconds, delisted, seriesLink: catalogLinks.series, makerLink: catalogLinks.maker,
            }} />
          </Suspense>
          {video.description && (
            <p className="text-sm text-[#8b949e] whitespace-pre-wrap leading-relaxed">
              {video.description}
            </p>
          )}

          <div className="text-xs text-[#8b949e] space-y-1">
            {video.product_released_at && (
              <div className="flex items-center gap-2">
                <span>発売日: {new Date(video.product_released_at).toLocaleDateString('ja-JP', { timeZone: 'Asia/Tokyo' })}</span>
                {isUpcomingRelease(video.product_released_at) && (
                  <span className="inline-flex items-center rounded-full bg-amber-100/20 border border-amber-400/40 px-2 py-0.5 text-xs text-amber-400">
                    予約作品
                  </span>
                )}
              </div>
            )}
            {/* 価格は有料の印象を与えるので、検索結果の説明文に使わせない。画面には出す */}
            {meta.map(([label, value]) => (
              <div key={label} data-nosnippet={label.endsWith('価格') ? '' : undefined}>
                {label}: {metaLinks[label] ? <Link href={metaLinks[label]} prefetch={false} className="underline hover:text-violet-400">{value}</Link> : value}
              </div>
            ))}
          </div>

          {/* ジャンル */}
          {tags.length > 0 && (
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
          )}
        </section>
      </div>
    </>
  );
}
