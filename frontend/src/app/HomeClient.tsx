'use client';

import { ChevronRight, ListVideo } from 'lucide-react';
import { trackEvent } from '@/lib/analytics';
import { useRouter } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import Footer from '@/components/Footer';

const jsonLd = {
  '@context': 'https://schema.org',
  '@type': 'WebSite',
  name: '性癖ラボ',
  url: 'https://www.seihekilab.com',
  description: '好きな作品や女優をリストにまとめて公開・シェアできるアダルト動画キュレーションサービス。',
  potentialAction: {
    '@type': 'SearchAction',
    target: 'https://www.seihekilab.com/tags',
    'query-input': 'required name=search_term_string',
  },
};

// 作成例。実在のユーザーのリストや作品画像は使わない
const EXAMPLES = [
  { title: '雨の日にじっくり観たい10本', tags: ['ドラマ', 'しっとり'], count: 10, tones: ['#3b2a6b', '#2b2450', '#4a2a5c'] },
  { title: '笑顔がいい女優まとめ', tags: ['女優', '明るい'], count: 8, tones: ['#5a2a48', '#3f2342', '#4d2c5e'] },
  { title: 'はじめての人にすすめる5本', tags: ['入門', '定番'], count: 5, tones: ['#233a5e', '#2b2d5c', '#1f4152'] },
];

const STEPS = [
  { title: '作品や女優を選ぶ', body: '気になったものをリストに追加します。テーマ別に何本でも作れます。' },
  { title: 'タイトルをつけて公開', body: 'こだわりが伝わる名前と、ひとことを添えます。' },
  { title: 'URLをシェア', body: 'URLひとつで、誰にでも見てもらえます。' },
];

function CreateListButton({ eventName }: { eventName: string }) {
  const router = useRouter();

  const handleClick = async () => {
    trackEvent(eventName);
    const { data: { user } } = await supabase.auth.getUser();
    if (!user) {
      window.dispatchEvent(new CustomEvent('open-register-modal'));
      return;
    }
    const username = user.user_metadata?.username as string | undefined;
    // ユーザー名が未設定の人は、設定画面を開く
    if (username) router.push(`/u/${username}`);
    else window.dispatchEvent(new Event('open-account-drawer'));
  };

  return (
    <button
      onClick={handleClick}
      className="inline-flex items-center justify-center gap-2 rounded-full bg-violet-600 px-9 py-4 text-base font-black text-white transition-colors hover:bg-violet-500"
    >
      リストを作る（無料）
      <ChevronRight size={18} />
    </button>
  );
}

export default function HomeClient() {
  return (
    <>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }} />
      <main className="min-h-screen w-full text-[#e6edf3]">

        {/* ヒーロー */}
        <section className="relative overflow-hidden px-4 pb-12 pt-14 text-center sm:pt-20">
          <div className="pointer-events-none absolute inset-0" style={{ background: 'radial-gradient(ellipse 70% 60% at 50% 0%, rgba(124,58,237,0.22) 0%, transparent 70%)' }} />
          <div className="relative mx-auto max-w-2xl">
            <p className="mb-4 text-xs font-bold tracking-[0.25em] text-violet-300">AV キュレーション</p>
            <h1 className="mb-5 text-[32px] font-black leading-[1.35] sm:text-[52px] sm:leading-[1.3]">
              好きな作品を、<br />
              <span className="text-violet-400">リストで紹介</span>しよう
            </h1>
            <p className="mb-8 text-sm leading-relaxed text-[#c9d1d9] sm:text-base">
              作品や女優をまとめて、URLひとつでシェア。
            </p>
            <CreateListButton eventName="home_hero_cta_click" />
            <p className="mt-3 text-xs text-[#8b949e]">無料・18歳以上対象</p>
          </div>
        </section>

        {/* リストの作成例 */}
        <section className="px-4 pb-16">
          <div className="mx-auto max-w-4xl">
            <h2 className="mb-4 text-center text-sm font-bold text-[#8b949e]">こんなリストが作れます（作成例）</h2>
            <ul className="grid gap-3 sm:grid-cols-3">
              {EXAMPLES.map((list) => (
                <li key={list.title} className="rounded-2xl border border-[#30363d] bg-[#161b22] p-3">
                  <div className="mb-3 grid grid-cols-3 gap-1" aria-hidden="true">
                    {list.tones.map((tone, i) => (
                      <div key={i} className="flex aspect-[4/3] items-center justify-center rounded-lg" style={{ background: tone }}>
                        <ListVideo size={18} className="text-white/25" />
                      </div>
                    ))}
                  </div>
                  <p className="mb-2 text-sm font-bold">{list.title}</p>
                  <div className="flex items-center gap-1.5 text-[11px]">
                    {list.tags.map((tag) => (
                      <span key={tag} className="rounded-full border border-violet-700/40 bg-violet-900/30 px-2 py-0.5 text-violet-300">{tag}</span>
                    ))}
                    <span className="ml-auto text-[#8b949e]">{list.count}本</span>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </section>

        {/* 作り方 */}
        <section className="px-4 pb-16">
          <div className="mx-auto max-w-2xl">
            <h2 className="mb-6 text-center text-xl font-black sm:text-2xl">3ステップで公開</h2>
            <ol className="space-y-3">
              {STEPS.map((step, i) => (
                <li key={step.title} className="flex gap-4 rounded-2xl border border-[#30363d] bg-[#161b22] p-4">
                  <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-violet-600 text-sm font-black text-white">{i + 1}</span>
                  <div>
                    <p className="text-[15px] font-bold">{step.title}</p>
                    <p className="text-sm leading-relaxed text-[#8b949e]">{step.body}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>
        </section>

        {/* 締めのCTA */}
        <section className="px-4 pb-4 text-center">
          <div className="mx-auto max-w-2xl rounded-2xl border border-violet-700/40 bg-violet-900/20 px-5 py-8">
            <h2 className="mb-6 text-xl font-black">あなたのこだわりを、<br />リストにしてみませんか？</h2>
            <CreateListButton eventName="home_footer_cta_click" />
            <p className="mt-4 text-[11px] text-[#8b949e]">
              アフィリエイトIDをお持ちなら、紹介を収益につなげることもできます。
            </p>
          </div>
        </section>

      </main>
      <Footer />
    </>
  );
}
