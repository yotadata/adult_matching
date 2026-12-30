import Link from 'next/link';

export type ChipLink = { href: string; name: string; nofollow?: boolean };

// 見出し付きのリンクの並び。項目がなければ何も出さない
export default function LinkChips({ label, items, moreHref }: { label: string; items: ChipLink[]; moreHref?: string }) {
  if (items.length === 0) return null;
  return (
    <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
      <span className="text-[#8b949e]">{label}</span>
      {items.map((i) => (
        <Link key={i.href} href={i.href} prefetch={false} rel={i.nofollow ? 'nofollow' : undefined} className="rounded-full border border-[#30363d] px-3 py-1 text-[#e6edf3] hover:text-violet-400">
          {i.name}
        </Link>
      ))}
      {moreHref && (
        <Link href={moreHref} prefetch={false} aria-label={`${label}をもっと見る`} className="px-1 text-violet-400 hover:underline">
          もっと見る
        </Link>
      )}
    </div>
  );
}
