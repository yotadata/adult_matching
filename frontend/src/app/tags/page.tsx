import { Metadata } from 'next';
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
  description: `アダルト動画のジャンル・カテゴリ一覧。中出し・巨乳・人妻・素人など275ジャンルの作品を${SITE_NAME}でまとめてチェックできます。`,
  alternates: { canonical: `${SITE_URL}/tags` },
  openGraph: {
    title: `AV動画 ジャンル一覧 | ${SITE_NAME}`,
    description: `アダルト動画のジャンル・カテゴリ一覧。275ジャンルの作品をチェック。`,
    url: `${SITE_URL}/tags`,
    siteName: SITE_NAME,
    type: 'website',
    locale: 'ja_JP',
  },
};

// 件数と画像をデプロイ時のまま固定しない。取得に失敗しても次の作り直しで直る
export const revalidate = 3600;

type TagWithCount = { id: string; name: string; video_count: number };

async function getTagsWithCount(): Promise<TagWithCount[]> {
  const { data, error } = await supabase.rpc('get_tags_with_count');
  if (error || !data) {
    const { data: tags } = await supabase.from('tags').select('id, name').order('name');
    return (tags ?? []).map((t) => ({ ...t, video_count: 0 }));
  }
  return data as TagWithCount[];
}

type Cover = { id: string; source: string | null; thumbnail_url: string | null; image_urls: string[] | null };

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
  const { data: coverData } = await supabase.rpc('get_tag_covers', { p_tag_ids: popular.map((t) => t.id) });
  const covers = pickCovers(popular, (coverData ?? {}) as Record<string, Cover[]>);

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
