import { Metadata } from 'next';
import { unstable_cache } from 'next/cache';
import Link from 'next/link';
import FallbackImg from '@/components/FallbackImg';
import TagCloud from '@/components/TagCloud';
import { WorkCardThumb, WORK_CARD_IMAGE } from '@/components/WorkCard';
import { SPEC_TAG_NAMES } from '@/lib/specTags';
import { resolveThumbnail } from '@/utils/thumbnail';
import { supabase } from '@/lib/supabase';

const SITE_URL = 'https://www.seihekilab.com';
const SITE_NAME = '性癖ラボ';

export const metadata: Metadata = {
  title: { absolute: `AV動画 ジャンル一覧 | ${SITE_NAME}` },
  description: `アダルト動画のジャンル・カテゴリ一覧。中出し・巨乳・人妻・素人などのジャンルから作品を${SITE_NAME}でまとめてチェックできます。`,
  alternates: { canonical: `${SITE_URL}/tags` },
  openGraph: {
    title: `AV動画 ジャンル一覧 | ${SITE_NAME}`,
    description: `アダルト動画のジャンル・カテゴリ一覧。`,
    url: `${SITE_URL}/tags`,
    siteName: SITE_NAME,
    type: 'website',
    locale: 'ja_JP',
  },
};

type TagWithCount = { id: string; name: string; video_count: number };

// ビルド時の結果を固定せず、DB の失敗は 5xx にする。読むのは事前集計の数百行だけ
export const dynamic = 'force-dynamic';

// 作品があるジャンルだけを、件数の多い順で返す
async function getTagsWithCount(): Promise<TagWithCount[]> {
  const { data, error } = await supabase
    .from('tags')
    .select('id, name, tag_video_totals!inner(video_count)')
    .gt('tag_video_totals.video_count', 0);
  if (error) throw new Error(`Failed to load tags (${error.code})`);
  const rows = data as unknown as { id: string; name: string; tag_video_totals: { video_count: number } }[];
  return rows
    .map((t) => ({ id: t.id, name: t.name, video_count: t.tag_video_totals.video_count }))
    .sort((a, b) => b.video_count - a.video_count || a.name.localeCompare(b.name, 'ja'));
}

type Cover = { id: string; source: string | null; thumbnail_url: string | null; image_urls: string[] | null };

// 画像の候補は重いので 1 時間使い回す。失敗は保存せず、画像の枠を出さないだけにする
const getTagCovers = unstable_cache(async (tagIds: string[]) => {
  const { data, error } = await supabase.rpc('get_tag_covers', { p_tag_ids: tagIds });
  if (error) throw new Error(`Failed to load tag covers (${error.code})`);
  return data as Record<string, Cover[]> | null;
}, ['tag-covers'], { revalidate: 3600 });

// ジャンルごとの画像。同じ作品が何枚も並ばないように選ぶ
function pickCovers(tags: TagWithCount[], candidates: Record<string, Cover[]>): Map<string, Cover> {
  const used = new Set<string>();
  const picked = new Map<string, Cover>();
  for (const tag of tags) {
    const list = candidates[tag.id] ?? [];
    const cover = list.find((c) => !used.has(c.id)) ?? list[0];
    if (!cover) continue;
    used.add(cover.id);
    picked.set(tag.id, cover);
  }
  return picked;
}

export default async function TagsPage() {
  const tags = await getTagsWithCount();
  const genres = tags.filter((t) => !SPEC_TAG_NAMES.has(t.name));
  const specs = tags.filter((t) => SPEC_TAG_NAMES.has(t.name));
  // VR はサイト上でサンプルを再生できないため、上部のおすすめには出さない
  const popular = genres.filter((t) => !t.name.includes('VR')).slice(0, 12);
  const coverData = await getTagCovers(popular.map((t) => t.id)).catch(() => null);
  const covers = pickCovers(popular, coverData ?? {});

  const jsonLd = {
    '@context': 'https://schema.org',
    '@type': 'CollectionPage',
    name: 'AV動画 ジャンル一覧',
    description: 'アダルト動画のジャンル・カテゴリ一覧',
    url: `${SITE_URL}/tags`,
  };

  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />

      <div className="px-4 py-4">
        <nav className="text-xs text-[#8b949e] mb-4 flex flex-wrap gap-1">
          <Link href="/" className="hover:text-[#8b949e]">ホーム</Link>
          <span>/</span>
          <span className="text-[#8b949e]">ジャンル一覧</span>
        </nav>

        <div className="mb-6">
          <h1 className="text-xl font-bold text-[#e6edf3] mb-1">AV動画 ジャンル一覧</h1>
          <p className="text-sm text-[#8b949e]">全 {tags.length} ジャンル</p>
        </div>

        {covers.size > 0 && (
          <section className="mb-8">
            <h2 className="mb-3 text-base font-bold text-[#e6edf3]">人気ジャンル</h2>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6">
              {popular.map((tag) => {
                const cover = covers.get(tag.id);
                if (!cover) return null;
                const { primary, fallback } = resolveThumbnail(cover);
                return (
                  <Link key={tag.id} href={`/tags/${tag.id}`} prefetch={false} data-nav-placement="tags_popular" className="group block">
                    <WorkCardThumb className="rounded-lg">
                      {primary && <FallbackImg primary={primary} fallback={fallback} alt="" loading="lazy" className={WORK_CARD_IMAGE} />}
                    </WorkCardThumb>
                    <p className="mt-1.5 text-sm font-bold text-[#e6edf3] group-hover:text-violet-400">{tag.name}</p>
                  </Link>
                );
              })}
            </div>
          </section>
        )}

        {tags.length === 0 ? (
          <p className="py-10 text-center text-sm text-[#8b949e]">表示できるジャンルがありません。時間をおいて再読み込みしてください。</p>
        ) : (
          <TagCloud genres={genres} specs={specs} />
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
