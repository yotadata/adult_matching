import type { Metadata } from 'next';
import Link from 'next/link';
import { Building2, ChevronRight, Library, Tags, User } from 'lucide-react';
import CreateListButton from '@/components/CreateListButton';
import FallbackImg from '@/components/FallbackImg';
import Footer from '@/components/Footer';
import LpCtaButton from '@/components/LpCtaButton';
import LpHero from '@/components/LpHero';
import ListStack from '@/components/ListStack';
import { WorkCardThumb, WORK_CARD_IMAGE, WORK_CARD_TITLE } from '@/components/WorkCard';
import { supabase } from '@/lib/supabase';
import { resolveThumbnail } from '@/utils/thumbnail';

const TITLE = '性癖ラボ | 好みのAV作品が見つかる・リストで紹介';
const DESCRIPTION = '人気作品・女優・ジャンル・ユーザーの公開リストから、好みのAV作品を探せます。好きな作品はリストにまとめて公開・シェアできます。';

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  alternates: { canonical: 'https://www.seihekilab.com' },
  openGraph: { title: TITLE, description: DESCRIPTION, url: 'https://www.seihekilab.com' },
};

// ランキングは週次、リストの追加もまれなので、10 分ごとに作り直せば足りる
export const revalidate = 600;

const jsonLd = {
  '@context': 'https://schema.org',
  '@type': 'WebSite',
  name: '性癖ラボ',
  url: 'https://www.seihekilab.com',
  description: DESCRIPTION,
};

type Cover = { source: string | null; thumbnail_url: string | null; image_urls: string[] | null };
type PopularVideo = Cover & { id: string; title: string | null };
type PublicList = { token: string; title: string | null; display_name: string; video_count: number; cover: Cover };

const PRIMARY = 'inline-flex w-full items-center justify-center gap-2 rounded-full bg-violet-600 px-9 py-4 text-base font-black text-white transition-colors hover:bg-violet-500 sm:w-auto';
const SECONDARY = 'inline-flex w-full items-center justify-center gap-2 rounded-full border border-violet-500/50 px-9 py-4 text-base font-black text-violet-200 transition-colors hover:bg-violet-500/10 sm:w-auto';

function Thumb({ cover }: { cover: Cover }) {
  const { primary, fallback } = resolveThumbnail(cover);
  return (
    <WorkCardThumb>
      {primary && <FallbackImg primary={primary} fallback={fallback} alt="" loading="lazy" className={WORK_CARD_IMAGE} />}
    </WorkCardThumb>
  );
}

export default async function HomePage() {
  // 取れなかった枠は出さない
  const [videoResult, listResult] = await Promise.all([
    supabase.rpc('get_top_page_videos', { p_limit: 8 }),
    supabase.rpc('get_recent_public_lists', { p_limit: 4 }),
  ]);
  const videos = (videoResult.data ?? []) as PopularVideo[];
  const lists = (listResult.data ?? []) as PublicList[];

  return (
    <>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }} />
      <main className="min-h-page w-full text-[#e6edf3]">
        <LpHero>
          <LpCtaButton href="/explore" label="作品を探す" eventName="home_hero_explore_click" className={PRIMARY} />
          <CreateListButton eventName="home_hero_cta_click" className={SECONDARY}>
            リストを作る（無料）
          </CreateListButton>
        </LpHero>

        {videos.length > 0 && (
          <section className="px-4 pb-12">
            <div className="mx-auto max-w-5xl">
              <h2 className="mb-4 text-lg font-black sm:text-xl">人気の作品</h2>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {videos.map((video) => (
                  <Link key={video.id} href={`/videos/${video.id}`} prefetch={false} data-nav-placement="home_popular" className="block">
                    <Thumb cover={video} />
                    <p className={`${WORK_CARD_TITLE} mt-1.5`}>{video.title}</p>
                  </Link>
                ))}
              </div>
              <Link href="/explore" className="mt-4 flex items-center justify-center gap-1 text-sm font-bold text-violet-300 hover:text-violet-200">
                作品をもっと探す
                <ChevronRight size={16} />
              </Link>
            </div>
          </section>
        )}

        <section className="px-4 pb-12">
          <div className="mx-auto grid max-w-5xl gap-2 sm:grid-cols-2">
            {[
              { href: '/performers', Icon: User, title: '女優から探す', body: '名前や50音順でたどれます。' },
              { href: '/tags', Icon: Tags, title: 'ジャンルから探す', body: '気になるジャンルの作品を一覧で。' },
              { href: '/makers', Icon: Building2, title: 'メーカーから探す', body: 'メーカーごとの作品を新しい順に。' },
              { href: '/series', Icon: Library, title: 'シリーズから探す', body: '気に入ったシリーズの続きをまとめて。' },
            ].map(({ href, Icon, title, body }) => (
              <Link key={href} href={href} data-nav-placement="home_entrance" className="flex items-center gap-4 rounded-2xl border border-[#30363d] bg-[#161b22] p-4 transition-colors hover:border-violet-500/50">
                <Icon size={24} className="shrink-0 text-violet-300" />
                <span className="flex-1">
                  <span className="block text-[15px] font-bold">{title}</span>
                  <span className="block text-sm text-[#8b949e]">{body}</span>
                </span>
                <ChevronRight size={18} className="shrink-0 text-[#8b949e]" />
              </Link>
            ))}
          </div>
        </section>

        {lists.length > 0 && (
          <section className="px-4 pb-12">
            <div className="mx-auto max-w-5xl">
              <h2 className="mb-4 text-lg font-black sm:text-xl">みんなのリスト</h2>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {lists.map((list) => (
                  <Link key={list.token} href={`/list/${list.token}`} prefetch={false} data-nav-placement="home_lists" className="block overflow-hidden rounded-lg border border-[#30363d] bg-[#161b22] transition-colors hover:border-violet-500/50">
                    <Thumb cover={list.cover} />
                    <div className="p-2">
                      <p className="line-clamp-2 text-sm font-bold leading-snug">{list.title ?? '無題のリスト'}</p>
                      <p className={`${WORK_CARD_TITLE} mt-1`}>{list.display_name} ・ {list.video_count.toLocaleString('ja-JP')}本</p>
                    </div>
                  </Link>
                ))}
              </div>
            </div>
          </section>
        )}

        <section className="px-4 pb-4">
          <div className="mx-auto grid max-w-5xl items-center gap-10 rounded-2xl border border-violet-700/40 bg-violet-900/20 px-5 py-10 lg:grid-cols-2">
            <div className="text-center lg:text-left">
              <h2 className="mb-3 text-2xl font-black">好きな作品を、リストにしよう。</h2>
              <p className="mb-6 text-sm leading-loose text-[#c9d1d9]">
                作品や女優を選んで、タイトルをつけて公開。
                <br />
                URLひとつで紹介できます。
              </p>
              <CreateListButton eventName="home_footer_cta_click" className={PRIMARY}>
                リストを作る（無料）
                <ChevronRight size={18} />
              </CreateListButton>
              <p className="mt-4 text-[11px] text-[#8b949e]">
                アフィリエイトIDをお持ちなら、紹介を収益につなげることもできます。
              </p>
            </div>
            <div className="pb-6">
              <ListStack />
            </div>
          </div>
        </section>
      </main>
      <Footer />
    </>
  );
}
