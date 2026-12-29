import { Shippori_Mincho_B1 } from 'next/font/google';

const mincho = Shippori_Mincho_B1({ weight: '800', subsets: ['latin'], preload: false, display: 'swap' });

export default function LpHero({ children }: { children: React.ReactNode }) {
  return (
    <section className="relative overflow-hidden px-5 pb-10 pt-10 sm:pt-16">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{ background: 'radial-gradient(60% 45% at 15% 10%, rgba(124,58,237,0.28), transparent 70%), radial-gradient(45% 40% at 90% 65%, rgba(168,71,126,0.20), transparent 70%)' }}
      />
      <div className="relative mx-auto max-w-3xl text-center">
        <h1
          className={`mb-5 text-[min(10vw,40px)] leading-[1.5] tracking-wide sm:text-[56px] sm:leading-[1.4] ${mincho.className}`}
          style={{ fontFeatureSettings: '"palt"' }}
        >
          好みの作品が、
          <br />
          <span className="text-violet-300">見つかる</span>。
        </h1>
        <p className="mb-7 text-sm leading-loose text-[#c9d1d9] sm:text-base">
          性癖ラボは、
          <br className="sm:hidden" />
          好みのAV作品が見つかるサイトです。
          <br />
          人気の作品、女優、ジャンル、
          <br className="sm:hidden" />
          みんなのリストから探せます。
        </p>
        <div className="flex flex-col items-center justify-center gap-3 sm:flex-row">{children}</div>
        <p className="mt-3 text-xs text-[#8b949e]">無料・18歳以上対象</p>
      </div>
    </section>
  );
}
