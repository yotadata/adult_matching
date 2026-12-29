import Link from 'next/link';
import { Sparkles, Compass, User, Tags, Library } from 'lucide-react';

const TABS = [
  { key: 'recommend', href: '/grid', label: 'おすすめ', Icon: Sparkles },
  { key: 'explore', href: '/explore', label: '検索', Icon: Compass },
  { key: 'performers', href: '/performers', label: '女優', Icon: User },
  { key: 'tags', href: '/tags', label: 'ジャンル', Icon: Tags },
  { key: 'series', href: '/series', label: 'シリーズ', Icon: Library },
] as const;

// タブを出すのは一覧の画面だけ（詳細ページには出さない）
export function subTabFor(pathname: string | null) {
  // メーカー一覧にはタブがないが、他の探し方に移れるように、選択なしで出す
  if (pathname === '/makers') return 'none' as const;
  return TABS.find((tab) => tab.href === pathname)?.key;
}

export default function BrowseSubTabs({ active }: { active: (typeof TABS)[number]['key'] | 'none' }) {
  return (
    <nav aria-label="さがす方法" data-nav-placement="browse_tabs" className="flex h-11 items-center gap-1 overflow-x-auto px-4">
      {TABS.map(({ key, href, label, Icon }) => (
        <Link
          key={key}
          href={href}
          prefetch={false}
          // 狭い画面では横にはみ出すので、選択中のタブが見える位置まで送る
          ref={key === active ? (el) => el?.scrollIntoView({ block: 'nearest', inline: 'nearest' }) : undefined}
          aria-current={key === active ? 'page' : undefined}
          className={`flex shrink-0 items-center gap-1 px-2.5 py-1.5 sm:px-4 sm:gap-1.5 rounded-full text-[13px] sm:text-sm font-bold transition-colors ${
            key === active ? 'bg-violet-600 text-white' : 'text-[#8b949e] hover:text-[#e6edf3] hover:bg-white/5'
          }`}
        >
          <Icon size={14} />
          {label}
        </Link>
      ))}
    </nav>
  );
}
