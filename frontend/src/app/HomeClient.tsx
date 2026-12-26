'use client';

import { ChevronRight } from 'lucide-react';
import { trackEvent } from '@/lib/analytics';
import { useRouter } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import Footer from '@/components/Footer';
import LpHero from '@/components/LpHero';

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
        <LpHero>
          <CreateListButton eventName="home_hero_cta_click" />
        </LpHero>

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
