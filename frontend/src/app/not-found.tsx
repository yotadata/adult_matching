import Link from 'next/link';

export default function NotFoundPage() {
  return (
    <main className="flex min-h-[calc(100vh-75px)] w-full items-center justify-center px-4 text-center text-[#e6edf3]">
      <div className="max-w-md space-y-4">
        <p className="text-sm tracking-[0.3em] text-[#8b949e]">404</p>
        <h1 className="text-xl font-bold">ページが見つかりません</h1>
        <p className="text-sm leading-relaxed text-[#8b949e]">
          リンクが古いか、ページが廃止された可能性があります。
        </p>
        <div className="flex flex-wrap justify-center gap-3 pt-2">
          <Link href="/" className="rounded-full bg-violet-600 px-6 py-2.5 text-sm font-bold text-white transition-colors hover:bg-violet-500">
            トップに戻る
          </Link>
          <Link href="/explore" className="rounded-full border border-[#30363d] px-6 py-2.5 text-sm font-bold transition-colors hover:bg-[#161b22]">
            作品をさがす
          </Link>
        </div>
      </div>
    </main>
  );
}
