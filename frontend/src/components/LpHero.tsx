import { Heart, Link2 } from 'lucide-react';
import { Shippori_Mincho_B1 } from 'next/font/google';

const mincho = Shippori_Mincho_B1({ weight: '800', subsets: ['latin'], preload: false, display: 'swap' });

// 作成例。実在のユーザーのリストや作品画像は使わない。後ろから順に重ねる
const BACK_LISTS = [
  { title: '美乳好きに刺さる5本', count: 5, className: 'top-0 -rotate-[3deg] bg-[#1a2238] border-[#33406a]' },
  { title: '推し女優のベスト作品まとめ', count: 8, className: 'top-[58px] rotate-[2.5deg] bg-[#2a1a30] border-[#5a3560]' },
];

const FRONT_LIST = { title: '何度も観返した人妻もの10選', tags: ['人妻', 'ドラマ'], count: 10 };

const ROWS = [
  { thumb: 'linear-gradient(135deg, #7c3aed, #3b2a6b)', width: 'w-4/5' },
  { thumb: 'linear-gradient(135deg, #a8477e, #4a2a5c)', width: 'w-3/5' },
  { thumb: 'linear-gradient(135deg, #3d6bb3, #26305c)', width: 'w-2/3' },
];

function ListStack() {
  return (
    <figure aria-label="リストの作成例" className="relative mx-auto h-[420px] w-full max-w-[340px]">
      {BACK_LISTS.map((list) => (
        <div key={list.title} className={`absolute inset-x-0 h-[240px] rounded-3xl border px-5 py-4 shadow-2xl shadow-black/50 ${list.className}`}>
          <p className="flex items-baseline justify-between gap-2 text-sm font-bold">
            {list.title}
            <span className="shrink-0 text-[11px] font-normal text-[#c9d1d9]">{list.count}本</span>
          </p>
        </div>
      ))}

      <div className="absolute inset-x-0 top-[118px] -rotate-1 rounded-3xl border border-violet-500/50 bg-[#161b22] p-5 text-left shadow-2xl shadow-violet-950/60">
        <p className="mb-2 text-[15px] font-black">{FRONT_LIST.title}</p>
        <div className="mb-4 flex items-center gap-1.5 text-[11px]">
          {FRONT_LIST.tags.map((tag) => (
            <span key={tag} className="rounded-full border border-violet-700/40 bg-violet-900/30 px-2 py-0.5 text-violet-300">{tag}</span>
          ))}
          <span className="ml-auto text-[#8b949e]">全{FRONT_LIST.count}本</span>
        </div>
        <ol className="space-y-2.5" aria-hidden="true">
          {ROWS.map((row, i) => (
            <li key={i} className="flex items-center gap-3">
              <span className={`w-4 text-center text-xl text-violet-300 ${mincho.className}`}>{i + 1}</span>
              <span className="h-11 w-16 shrink-0 rounded-lg" style={{ background: row.thumb }} />
              <span className="flex-1 space-y-1.5">
                <span className={`block h-2 rounded-full bg-[#30363d] ${row.width}`} />
                <span className="block h-2 w-2/5 rounded-full bg-[#21262d]" />
              </span>
              <Heart size={14} className="shrink-0 text-pink-500" fill="currentColor" />
            </li>
          ))}
        </ol>
      </div>

      <span className="lp-float absolute -bottom-1 right-2 flex items-center gap-1.5 rounded-full bg-[#e6edf3] px-3.5 py-2 text-xs font-black text-[#0d1117] shadow-xl">
        <Link2 size={14} />
        URLひとつでシェア
      </span>
      <figcaption className="absolute -bottom-7 left-0 right-0 text-center text-[11px] text-[#8b949e]">作成例</figcaption>
    </figure>
  );
}

export default function LpHero({ children }: { children: React.ReactNode }) {
  return (
    <section className="relative overflow-hidden px-5 pb-20 pt-10 sm:pt-16">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{ background: 'radial-gradient(60% 45% at 15% 10%, rgba(124,58,237,0.28), transparent 70%), radial-gradient(45% 40% at 90% 65%, rgba(168,71,126,0.20), transparent 70%)' }}
      />
      {/* 背景の大きな透かし文字 */}
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute -right-6 -top-6 select-none text-[180px] leading-none text-white/[0.025] sm:text-[340px] ${mincho.className}`}
      >
        偏愛
      </span>

      <div className="relative mx-auto grid max-w-5xl items-center gap-12 lg:grid-cols-[1.15fr_1fr]">
        <div className="text-center lg:text-left">
          <p className="mb-6 flex items-center justify-center gap-3 text-[11px] font-bold tracking-[0.3em] text-violet-300 lg:justify-start">
            <span aria-hidden="true" className="h-px w-8 bg-violet-400/60" />
            AVキュレーション
            <span aria-hidden="true" className="h-px w-8 bg-violet-400/60 lg:hidden" />
          </p>
          <h1
            className={`mb-6 whitespace-nowrap text-[min(10vw,44px)] leading-[1.5] tracking-wide sm:text-[64px] sm:leading-[1.4] ${mincho.className}`}
            style={{ fontFeatureSettings: '"palt"' }}
          >
            その
            <span className="text-violet-300" style={{ background: 'linear-gradient(transparent 70%, rgba(124,58,237,0.55) 70%)' }}>偏愛</span>
            、
            <br />
            リストにしよう。
          </h1>
          <p className="mb-8 text-sm leading-loose text-[#c9d1d9] sm:text-base">
            好きな作品や女優をまとめて、
            <br className="sm:hidden" />
            URLひとつで紹介できます。
          </p>
          {children}
          <p className="mt-3 text-xs text-[#8b949e]">無料・18歳以上対象</p>
        </div>

        <ListStack />
      </div>
    </section>
  );
}
