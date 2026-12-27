import { Metadata } from 'next';
import Link from 'next/link';
import { notFound, permanentRedirect } from 'next/navigation';
import VideoListing from '@/components/VideoListing';
import VideoThumbnail from '@/components/VideoThumbnail';
import { WorkCardThumb } from '@/components/WorkCard';
import { CATALOG, CatalogKind, getCatalogEntry, getCatalogList, getCatalogRelatives, getCatalogVideoPage } from '@/lib/catalog';
import { PAGE_SIZE, lastPageOf, pageHref, parsePage } from '@/lib/videoListing';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';

type DetailProps = { params: Promise<{ id: string }>; searchParams: Promise<{ page?: string | string[] }> };

const date = (v: string | null) => (v ? new Date(v).toLocaleDateString('ja-JP', { timeZone: 'Asia/Tokyo' }) : null);

export async function catalogMetadata(kind: CatalogKind, { params, searchParams }: DetailProps): Promise<Metadata> {
  const { id } = await params;
  const page = parsePage((await searchParams).page);
  const entry = await getCatalogEntry(kind, id);
  const { path, label, title: titleOf } = CATALOG[kind];
  if (!entry || page === null || page > lastPageOf(entry.total)) return { title: { absolute: `${label}が見つかりません | ${SITE_NAME}` } };

  const total = entry.total.toLocaleString();
  const title = `${titleOf(entry.name, total)}${page > 1 ? `（${page}ページ目）` : ''} | ${SITE_NAME}`;
  const description = `${label}「${entry.name}」の作品一覧。${SITE_NAME}の収録は${total}作品で、発売日の新しい順に見られます。`;
  const url = `${SITE_URL}${pageHref(`${path}/${id}`, page)}`;
  return {
    title: { absolute: title },
    description,
    alternates: { canonical: url },
    // 2 ページ目以降は索引させない
    ...(page > 1 && { robots: { index: false, follow: true } }),
    openGraph: { title, description, url, siteName: SITE_NAME, type: 'website', locale: 'ja_JP' },
    twitter: { card: 'summary', title, description },
  };
}

function Chips({ label, items }: { label: string; items: { href: string; name: string }[] }) {
  if (items.length === 0) return null;
  return (
    <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
      <span className="text-[#8b949e]">{label}</span>
      {items.map((i) => (
        <Link key={i.href} href={i.href} prefetch={false} className="rounded-full border border-[#30363d] px-3 py-1 text-[#e6edf3] hover:text-violet-400">
          {i.name}
        </Link>
      ))}
    </div>
  );
}

export async function CatalogDetail({ kind, params, searchParams }: DetailProps & { kind: CatalogKind }) {
  const { id } = await params;
  const rawPage = (await searchParams).page;
  const page = parsePage(rawPage);
  const { path, label, heading } = CATALOG[kind];
  const basePath = `${path}/${id}`;
  if (page === null) notFound();
  if (rawPage !== undefined && page === 1) permanentRedirect(basePath);

  const entry = await getCatalogEntry(kind, id);
  if (!entry) notFound();
  const lastPage = lastPageOf(entry.total);
  if (page > lastPage) notFound();

  const [videos, relatives] = await Promise.all([getCatalogVideoPage(id, page), getCatalogRelatives(kind, entry)]);
  // 件数があるのに一覧が空なら不整合。空のページを 200 で返さない
  if (videos.length === 0) throw new Error('catalog listing is inconsistent with its count');

  const pageUrl = `${SITE_URL}${pageHref(basePath, page)}`;
  const jsonLd = [
    {
      '@context': 'https://schema.org', '@type': 'CollectionPage', name: heading(entry.name), url: pageUrl,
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
        { '@type': 'ListItem', position: 2, name: `${label}一覧`, item: `${SITE_URL}${path}` },
        { '@type': 'ListItem', position: 3, name: entry.name, item: `${SITE_URL}${basePath}` },
      ],
    },
  ];
  const sources = Object.entries(entry.bySource).map(([s, n]) => `${s} ${Number(n).toLocaleString()}`).join('、');
  const period = [date(entry.firstReleased), date(entry.latestReleased)].filter(Boolean).join(' 〜 ');

  return (
    <>
      {/* 名前は外部の値なので、script を閉じられないようにする */}
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd).replace(/</g, '\\u003c') }} />
      <div className="max-w-5xl mx-auto px-4 py-6">
        <nav className="text-xs text-[#8b949e] mb-4 flex flex-wrap gap-1">
          <Link href="/">ホーム</Link>
          <span>/</span>
          <Link href={path}>{label}一覧</Link>
          <span>/</span>
          <span>{entry.name}</span>
        </nav>

        <h1 className="text-xl font-bold text-[#e6edf3] mb-1">{heading(entry.name)}</h1>
        <p className="text-sm text-[#8b949e]">
          当サイトの収録 {entry.total.toLocaleString()} 作品
          {lastPage > 1 && `（発売日の新しい順・${page.toLocaleString()} / ${lastPage.toLocaleString()} ページ）`}
        </p>
        <p className="text-xs text-[#8b949e] mt-1 mb-4">
          {period && `発売日 ${period} ／ `}情報源 {sources} ／ 更新日 {date(entry.refreshedAt)}
        </p>

        <Chips label={kind === 'maker' ? 'シリーズ' : 'メーカー'}
          items={relatives.map((r) => ({ href: `${CATALOG[kind === 'maker' ? 'series' : 'maker'].path}/${r.id}`, name: r.name }))} />
        <Chips label="多い出演者" items={entry.topPerformers.map((p) => ({ href: `/performers/${p.id}`, name: p.name }))} />
        <Chips label="多いジャンル" items={entry.topTags.map((t) => ({ href: `/tags/${t.id}`, name: t.name }))} />

        <div className="mt-4">
          <VideoListing videos={videos} basePath={basePath} page={page} lastPage={lastPage} />
        </div>
      </div>
    </>
  );
}

export function catalogIndexMetadata(kind: CatalogKind): Metadata {
  const { path, label } = CATALOG[kind];
  const title = `${label}一覧 | ${SITE_NAME}`;
  const description = `${SITE_NAME}に収録している作品の${label}一覧です。`;
  return { title: { absolute: title }, description, alternates: { canonical: `${SITE_URL}${path}` } };
}

export async function CatalogIndex({ kind }: { kind: CatalogKind }) {
  const { path, label } = CATALOG[kind];
  const entries = await getCatalogList(kind);
  // 公開中の対象がないうちは、一覧も出さない
  if (entries.length === 0) notFound();
  const other = CATALOG[kind === 'maker' ? 'series' : 'maker'];
  return (
    <div className="max-w-5xl mx-auto px-4 py-6">
      <h1 className="text-xl font-bold text-[#e6edf3] mb-1">{label}一覧</h1>
      <p className="text-sm text-[#8b949e] mb-4">
        <Link href={other.path} className="underline">{other.label}一覧を見る</Link>
      </p>
      <ul className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-4">
        {entries.map((e) => (
          <li key={e.id}>
            <Link href={`${path}/${e.id}`} prefetch={false} className="group block">
              {e.cover && (
                <WorkCardThumb className="rounded-lg">
                  {/* 名前を下に出すので、画像は読み上げない */}
                  <VideoThumbnail
                    source={e.cover.source}
                    thumbnailUrl={e.cover.thumbnail_url}
                    imageUrls={e.cover.image_urls}
                    alt=""
                    fill
                    sizes="(max-width: 640px) 50vw, (max-width: 768px) 33vw, 25vw"
                    className="object-cover group-hover:scale-105 transition-transform duration-200"
                  />
                </WorkCardThumb>
              )}
              <p className="mt-1.5 text-sm text-[#e6edf3] line-clamp-2 group-hover:text-violet-400">{e.name}</p>
              <p className="text-xs text-[#8b949e]">{e.total.toLocaleString()} 作品</p>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
