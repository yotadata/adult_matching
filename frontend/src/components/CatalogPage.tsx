import { Metadata } from 'next';
import Link from 'next/link';
import { notFound, permanentRedirect } from 'next/navigation';
import CatalogCard from '@/components/CatalogCard';
import SeriesBrowser from '@/components/SeriesBrowser';
import VideoListing from '@/components/VideoListing';
import { CATALOG, CatalogKind, getCatalogEntry, getCatalogList, getCatalogRelatives, getCatalogVideoPage, getSiblingSeries, releasePeriod, type CatalogListItem } from '@/lib/catalog';
import { groupByMaker, paginateGroups } from '@/lib/seriesGroups';
import { PAGE_SIZE, lastPageOf, pageHref, parsePage } from '@/lib/videoListing';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';

type DetailProps = { params: Promise<{ id: string }>; searchParams: Promise<{ page?: string | string[] }> };

export async function catalogMetadata(kind: CatalogKind, { params, searchParams }: DetailProps): Promise<Metadata> {
  const { id } = await params;
  const page = parsePage((await searchParams).page);
  const entry = await getCatalogEntry(kind, id);
  const { path, label, title: titleOf } = CATALOG[kind];
  if (!entry || page === null || page > lastPageOf(entry.total)) return { title: { absolute: `${label}が見つかりません | ${SITE_NAME}` } };

  const total = entry.total.toLocaleString();
  const title = `${titleOf(entry.name, total)}${page > 1 ? `（${page}ページ目）` : ''} | ${SITE_NAME}`;
  const period = releasePeriod(entry);
  const description = `${label}「${entry.name}」の作品一覧。${SITE_NAME}の収録は${total}作品${period ? `（${period}）` : ''}で、発売日の新しい順に見られます。`;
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

  const [videos, relatives, siblings] = await Promise.all([
    getCatalogVideoPage(id, page),
    getCatalogRelatives(kind, entry),
    kind === 'series' ? getSiblingSeries(entry) : [],
  ]);
  const period = releasePeriod(entry);
  // 件数があるのに一覧が空なら不整合。空のページを 200 で返さない
  if (videos.length === 0) throw new Error('catalog listing is inconsistent with its count');

  // シリーズの親はメーカー。メーカーのページがないときは一覧を親にする
  const maker = kind === 'series' ? relatives[0] : undefined;
  const parent = maker
    ? { name: maker.name, path: `${CATALOG.maker.path}/${maker.id}` }
    : { name: `${label}一覧`, path };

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
        { '@type': 'ListItem', position: 2, name: parent.name, item: `${SITE_URL}${parent.path}` },
        { '@type': 'ListItem', position: 3, name: entry.name, item: `${SITE_URL}${basePath}` },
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
          <Link href={parent.path} prefetch={false}>{parent.name}</Link>
          <span>/</span>
          <span>{entry.name}</span>
        </nav>

        <h1 className="text-xl font-bold text-[#e6edf3] mb-1">{heading(entry.name)}</h1>
        <p className="text-sm text-[#8b949e] mb-4">
          当サイトの収録 {entry.total.toLocaleString()} 作品
          {period && `（${period}）`}
          {lastPage > 1 && `（発売日の新しい順・${page.toLocaleString()} / ${lastPage.toLocaleString()} ページ）`}
        </p>

        <Chips label={kind === 'maker' ? 'シリーズ' : 'メーカー'}
          items={relatives.map((r) => ({ href: `${CATALOG[kind === 'maker' ? 'series' : 'maker'].path}/${r.id}`, name: r.name }))} />
        <Chips label="多い出演者" items={entry.topPerformers.map((p) => ({ href: `/performers/${p.id}`, name: p.name }))} />
        <Chips label="多いジャンル" items={entry.topTags.map((t) => ({ href: `/tags/${t.id}`, name: t.name }))} />

        <div className="mt-4">
          <VideoListing videos={videos} basePath={basePath} page={page} lastPage={lastPage} />
        </div>

        <div className="mt-6">
          <Chips label="同じメーカーのシリーズ" items={siblings.map((s) => ({ href: `${CATALOG.series.path}/${s.id}`, name: s.name }))} />
        </div>
      </div>
    </>
  );
}

const GENRE_LIMIT = 16;

// 該当するシリーズが多い順のジャンル
function topGenres(entries: CatalogListItem[]): string[] {
  const counts = new Map<string, number>();
  for (const entry of entries) for (const g of entry.genres) counts.set(g, (counts.get(g) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, GENRE_LIMIT).map(([g]) => g);
}

export function catalogIndexMetadata(kind: CatalogKind, page = 1): Metadata {
  const { path, label } = CATALOG[kind];
  const title = `${label}一覧${page > 1 ? `（${page}ページ目）` : ''} | ${SITE_NAME}`;
  const description = `${SITE_NAME}に収録している作品の${label}一覧です。`;
  return { title: { absolute: title }, description, alternates: { canonical: `${SITE_URL}${pageHref(path, page)}` } };
}

export async function CatalogIndex({ kind, page = 1 }: { kind: CatalogKind; page?: number }) {
  const { path, label } = CATALOG[kind];
  const entries = await getCatalogList(kind);
  // 公開中の対象がないうちは、一覧も出さない
  if (entries.length === 0) notFound();
  const pages = kind === 'series' ? paginateGroups(groupByMaker(entries)) : [];
  if (kind === 'series' && page > pages.length) notFound();
  return (
    <div className="max-w-5xl mx-auto px-4 py-6">
      <h1 className="text-xl font-bold text-[#e6edf3] mb-1">{label}一覧</h1>
      {kind === 'series' ? (
        <>
          <p className="text-sm text-[#8b949e] mb-4">メーカーごとに、人気のシリーズから並べています。</p>
          <SeriesBrowser items={pages[page - 1].flatMap((g) => g.items)} genres={topGenres(entries)} page={page} lastPage={pages.length} />
        </>
      ) : (
        <>
          <p className="text-sm text-[#8b949e] mb-4">
            <Link href={CATALOG.series.path} className="underline">シリーズ一覧を見る</Link>
          </p>
          <ul className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-4">
            {entries.map((e) => (
              <li key={e.id}>
                <CatalogCard href={`${path}/${e.id}`} name={e.name} total={e.total} cover={e.cover} sizes="(max-width: 640px) 50vw, (max-width: 768px) 33vw, 25vw" />
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}
