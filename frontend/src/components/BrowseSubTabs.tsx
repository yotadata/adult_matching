import Link from 'next/link';
import { Sparkles, Compass, User, Tags } from 'lucide-react';

const TABS = [
  { key: 'recommend', href: '/grid', label: 'おすすめ', Icon: Sparkles },
  { key: 'explore', href: '/explore', label: 'さがす', Icon: Compass },
  { key: 'performers', href: '/performers', label: '女優', Icon: User },
  { key: 'tags', href: '/tags', label: 'ジャンル', Icon: Tags },
] as const;

export default function BrowseSubTabs({ active, className = 'px-4 pt-3' }: { active: (typeof TABS)[number]['key']; className?: string }) {
  return (
    <nav aria-label="さがす方法" data-nav-placement="browse_tabs" className={`flex gap-1 overflow-x-auto ${className}`}>
      {TABS.map(({ key, href, label, Icon }) => (
        <Link
          key={key}
          href={href}
          prefetch={false}
          aria-current={key === active ? 'page' : undefined}
          className={`flex shrink-0 items-center gap-1 px-2.5 py-2 sm:px-4 sm:gap-1.5 rounded-full text-[13px] sm:text-sm font-bold transition-colors ${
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
