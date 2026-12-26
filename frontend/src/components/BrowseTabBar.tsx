'use client';

import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { useState, useEffect, useRef } from 'react';
import BrowseSubTabs, { subTabFor } from '@/components/BrowseSubTabs';
import {
  LayoutGrid, Layers, Heart, Tag, Users, X, UserCircle, ListVideo,
  Snail, Rabbit, Cat, Dog, Bird, Crown,
  type LucideIcon,
} from 'lucide-react';
import LikedVideosDrawer from '@/components/LikedVideosDrawer';
import AccountManagementDrawer from '@/components/AccountManagementDrawer';
import Image from 'next/image';
import { supabase } from '@/lib/supabase';

type Level = {
  min: number;
  max: number;
  label: string;
  Icon: LucideIcon;
  color: string;
  iconColor: string;
  borderColor: string;
};

const LEVELS: Level[] = [
  { min: 0,   max: 1,   label: '未診断',       Icon: Snail,   color: 'from-gray-500 to-gray-400',     iconColor: 'text-gray-400',   borderColor: 'rgba(156,163,175,0.4)' },
  { min: 1,   max: 10,  label: '学習中',       Icon: Rabbit,  color: 'from-blue-500 to-cyan-400',     iconColor: 'text-cyan-400',   borderColor: 'rgba(34,211,238,0.4)'  },
  { min: 10,  max: 30,  label: '性癖覚醒中',   Icon: Cat,     color: 'from-yellow-500 to-amber-400',  iconColor: 'text-amber-400',  borderColor: 'rgba(251,191,36,0.4)'  },
  { min: 30,  max: 100, label: '性癖確立',     Icon: Dog,     color: 'from-orange-500 to-red-400',    iconColor: 'text-orange-400', borderColor: 'rgba(251,146,60,0.4)'  },
  { min: 100, max: 200, label: '性癖マスター', Icon: Bird,    color: 'from-violet-500 to-purple-400', iconColor: 'text-violet-400', borderColor: 'rgba(167,139,250,0.4)' },
  { min: 200, max: 400, label: '変態紳士',     Icon: Crown,   color: 'from-yellow-400 to-pink-400',   iconColor: 'text-yellow-400', borderColor: 'rgba(250,204,21,0.4)'  },
];

function getLevel(count: number): Level {
  return [...LEVELS].reverse().find((l) => count >= l.min) ?? LEVELS[0];
}

function getProgress(count: number): number {
  const lv = getLevel(count);
  const range = lv.max - lv.min;
  return Math.min(((count - lv.min) / range) * 100, 100);
}

function HeartParticle({ id, onDone }: { id: number; onDone: (id: number) => void }) {
  useEffect(() => {
    const t = setTimeout(() => onDone(id), 900);
    return () => clearTimeout(t);
  }, [id, onDone]);
  return (
    <div
      className="pointer-events-none fixed z-[9999] flex items-center gap-0.5 text-pink-400 text-sm font-bold select-none animate-float-heart"
      style={{ right: 72, bottom: 60 }}
    >
      <Heart size={14} fill="currentColor" />
      <span>+1</span>
    </div>
  );
}

type InsightTag = { id: string; name: string; cnt: number };
type InsightPerformer = { id: string; name: string; cnt: number };

function LevelUpOverlay({ level, likeCount, onDone, onOpenList }: { level: Level; likeCount: number; onDone: () => void; onOpenList: () => void }) {
  const { Icon } = level;
  const [tags, setTags] = useState<InsightTag[]>([]);
  const [performers, setPerformers] = useState<InsightPerformer[]>([]);

  useEffect(() => {
    (async () => {
      const [{ data: t }, { data: p }] = await Promise.all([
        supabase.rpc('get_user_liked_tags'),
        supabase.rpc('get_user_liked_performers'),
      ]);
      setTags(((t as InsightTag[] | null) ?? []).slice(0, 3));
      setPerformers(((p as InsightPerformer[] | null) ?? []).slice(0, 3));
    })();
  }, []);

  return (
    <div className="fixed inset-0 z-[9998] flex items-center justify-center bg-black/60 backdrop-blur-sm px-4">
      <div className="bg-[#0d1117] border border-violet-500/60 rounded-2xl w-full max-w-sm shadow-2xl shadow-violet-500/20 overflow-hidden">
        {/* ヘッダー */}
        <div className="relative px-6 pt-6 pb-4 text-center">
          <button onClick={onDone} className="absolute top-3 right-3 text-gray-500 hover:text-white transition-colors">
            <X size={18} />
          </button>
          <div className={`flex justify-center mb-2 ${level.iconColor}`}>
            <Icon size={40} strokeWidth={1.5} />
          </div>
          <div className="text-white text-lg font-extrabold tracking-wide">LEVEL UP!</div>
          <div className={`bg-gradient-to-r ${level.color} bg-clip-text text-transparent text-base font-bold`}>
            {level.label}
          </div>
        </div>

        {/* インサイト */}
        <div className="px-6 pb-4 space-y-4 border-t border-white/10 pt-4">
          <div className="text-center">
            <span className="text-gray-400 text-xs">累計いいね数</span>
            <div className="text-white text-3xl font-extrabold">{likeCount.toLocaleString('ja-JP')}</div>
          </div>
          {tags.length > 0 && (
            <div>
              <p className="text-gray-400 text-[11px] mb-2 flex items-center gap-1"><Tag size={10} />よく見るタグ</p>
              <div className="flex flex-wrap gap-1.5">
                {tags.map((tag) => (
                  <span key={tag.id} className="px-2.5 py-1 rounded-full bg-white/10 text-white text-xs font-semibold">
                    {tag.name} <span className="text-gray-400 font-normal">{tag.cnt}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
          {performers.length > 0 && (
            <div>
              <p className="text-gray-400 text-[11px] mb-2 flex items-center gap-1"><Users size={10} />お気に入り女優</p>
              <div className="flex flex-wrap gap-1.5">
                {performers.map((p) => (
                  <span key={p.id} className="px-2.5 py-1 rounded-full bg-pink-500/20 text-pink-300 text-xs font-semibold">
                    {p.name} <span className="text-pink-400/60 font-normal">{p.cnt}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* CTA */}
        <div className="px-6 pb-6">
          <button
            onClick={() => { onDone(); onOpenList(); }}
            className="w-full py-3 rounded-xl bg-violet-600 hover:bg-violet-500 text-white text-sm font-bold transition-colors flex items-center justify-center gap-2"
          >
            <Heart size={14} fill="currentColor" />
            いいねした作品を見る
          </button>
        </div>
      </div>
    </div>
  );
}

function listPageUrl(username: unknown): string | null {
  return typeof username === 'string' && username ? `/u/${encodeURIComponent(username)}` : null;
}

const pcNavClass = (current: boolean) =>
  `flex h-9 items-center gap-1.5 whitespace-nowrap rounded-full px-3 text-sm font-bold transition-colors ${current ? 'bg-white/10 text-violet-300' : 'text-[#8b949e] hover:bg-white/5 hover:text-[#e6edf3]'}`;

// 行き先があればリンク、なければボタンにする
function ListTab({ href, onOpen, className, children }: { href: string | null; onOpen: () => void; className: string; children: React.ReactNode }) {
  return href
    ? <Link href={href} className={className}>{children}</Link>
    : <button type="button" onClick={onOpen} className={className}>{children}</button>;
}

export default function BrowseTabBar() {
  const pathname = usePathname();
  const router = useRouter();
  const isGrid = ['/grid', '/explore', '/performers', '/tags'].some((p) => pathname.startsWith(p));
  const isSwipe = pathname.startsWith('/swipe');
  const isMyLists = pathname.startsWith('/u/');
  const subTab = subTabFor(pathname);
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [isAccountOpen, setIsAccountOpen] = useState(false);
  const [likeCount, setLikeCount] = useState<number | null>(null);
  const [isLoggedIn, setIsLoggedIn] = useState<boolean | null>(null);
  // 自分のリストページ。未ログインやユーザー名のないアカウントでは null
  const [myPageUrl, setMyPageUrl] = useState<string | null>(null);
  const [particles, setParticles] = useState<number[]>([]);
  const [levelUpLevel, setLevelUpLevel] = useState<Level | null>(null);
  const prevLevelRef = useRef<Level | null>(null);
  const particleIdRef = useRef(0);

  useEffect(() => {
    const handler = () => setIsDrawerOpen(true);
    const openAccount = () => setIsAccountOpen(true);
    window.addEventListener('open-liked-drawer', handler);
    window.addEventListener('open-account-drawer', openAccount);
    return () => {
      window.removeEventListener('open-liked-drawer', handler);
      window.removeEventListener('open-account-drawer', openAccount);
    };
  }, []);

  useEffect(() => {
    const fetchCount = async () => {
      const { data: { user } } = await supabase.auth.getUser();
      if (!user) { setLikeCount(0); setIsLoggedIn(false); return; }
      setIsLoggedIn(true);
      setMyPageUrl(listPageUrl(user.user_metadata?.username));
      const { count } = await supabase
        .from('user_video_decisions')
        .select('*', { count: 'exact', head: true })
        .eq('user_id', user.id)
        .in('decision_type', ['swipe_like', 'grid_like']);
      const c = count ?? 0;
      setLikeCount(c);
      prevLevelRef.current = getLevel(c);
    };
    fetchCount();

    const { data: authListener } = supabase.auth.onAuthStateChange((_e, session) => {
      setIsLoggedIn(Boolean(session?.user));
      setMyPageUrl(listPageUrl(session?.user?.user_metadata?.username));
      if (!session?.user) setLikeCount(0);
    });

    const handler = () => {
      setParticles((prev) => [...prev, ++particleIdRef.current]);
      setLikeCount((prev) => {
        const next = (prev ?? 0) + 1;
        const newLevel = getLevel(next);
        if (prevLevelRef.current && newLevel.min !== prevLevelRef.current.min) {
          setLevelUpLevel(newLevel);
        }
        prevLevelRef.current = newLevel;
        return next;
      });
    };
    window.addEventListener('like-added', handler);
    return () => {
      window.removeEventListener('like-added', handler);
      authListener.subscription.unsubscribe();
    };
  }, []);

  // 行き先がないときは、未ログインなら登録画面、ログイン済みなら設定（共有URLを作れる）を開く
  const openMyLists = async () => {
    const { data: { session } } = await supabase.auth.getSession();
    if (!session?.user) {
      window.dispatchEvent(new CustomEvent('open-register-modal', { detail: { reason: 'lists' } }));
      return;
    }
    const url = listPageUrl(session.user.user_metadata?.username);
    if (url) router.push(url);
    else setIsAccountOpen(true);
  };

  const lv = likeCount !== null ? getLevel(likeCount) : null;
  const progress = likeCount !== null ? getProgress(likeCount) : 0;
  const nextLv = lv ? LEVELS[LEVELS.indexOf(lv) + 1] : null;

  return (
    <>
      {particles.map((id) => (
        <HeartParticle key={id} id={id} onDone={(rid) => setParticles((p) => p.filter((x) => x !== rid))} />
      ))}
      {levelUpLevel && <LevelUpOverlay level={levelUpLevel} likeCount={likeCount ?? 0} onDone={() => setLevelUpLevel(null)} onOpenList={() => setIsDrawerOpen(true)} />}

      <div className="fixed top-0 left-0 right-0 z-40 bg-[#0d1117]/95 backdrop-blur shadow-[0_1px_0_#21262d]">
        {/* PC はメニューを左に並べ、スマホは下部タブに出す */}
        <div className="relative flex h-[var(--header-h)] items-center gap-2 px-4">
          {/* 左: ロゴ＋PC用ナビ */}
          <div className="flex shrink-0 items-center gap-1">
            <Link href="/" className="flex-shrink-0 sm:mr-4">
              <Image src="/seiheki_lab_dark.png" alt="性癖ラボ" width={100} height={22} priority className="h-[18px] w-auto sm:h-[22px]" />
            </Link>
            {/* PCのみ表示 */}
            <nav aria-label="メインメニュー（PC）" className="hidden sm:flex items-center gap-1">
              {[
                { href: '/swipe', label: 'スワイプ', Icon: Layers, current: isSwipe },
                { href: '/explore', label: 'さがす', Icon: LayoutGrid, current: isGrid },
              ].map(({ href, label, Icon, current }) => (
                <Link key={label} href={href} className={pcNavClass(current)}>
                  <Icon size={16} /><span>{label}</span>
                </Link>
              ))}
              <ListTab href={myPageUrl} onOpen={openMyLists} className={pcNavClass(isMyLists)}>
                <ListVideo size={16} /><span>リスト</span>
              </ListTab>
            </nav>
          </div>

          {/* 中央: レベル表示 */}
          <div className="flex min-w-0 flex-1 items-center justify-center">
            {isSwipe && lv && (
              <div className="flex items-center gap-1 px-2 py-0.5 sm:px-3 sm:py-1 rounded-full border bg-[#0d1117]/80" style={{ borderColor: lv.borderColor }}>
                <lv.Icon size={12} className={lv.iconColor} strokeWidth={2} />
                <span className={`text-[10px] sm:text-xs font-extrabold bg-gradient-to-r ${lv.color} bg-clip-text text-transparent whitespace-nowrap`}>{lv.label}</span>
                <span className="text-[10px] sm:text-xs text-[#8b949e] whitespace-nowrap">
                  <Heart size={8} className="inline mr-0.5 text-pink-400" fill="currentColor" />
                  <span className="text-[#e6edf3] font-bold">{likeCount ?? 0}</span>
                  {nextLv && <span>/{nextLv.min}</span>}
                </span>
              </div>
            )}
          </div>

          {/* 右: アクション */}
          <div className="flex shrink-0 justify-end items-center gap-0.5">
            {isLoggedIn === false ? (
              <button onClick={() => window.dispatchEvent(new Event('open-auth-modal'))} className="flex h-8 sm:h-9 items-center px-3 sm:px-4 rounded-full bg-violet-600 hover:bg-violet-500 text-white transition-colors text-xs sm:text-sm font-bold">
                ログイン
              </button>
            ) : (
              <>
                <button onClick={() => setIsDrawerOpen(true)} className="flex items-center justify-center w-9 h-9 rounded-full text-[#8b949e] hover:text-pink-400 hover:bg-[#161b22] transition-colors" title="気になるリスト">
                  <Heart size={18} />
                </button>
                <button onClick={() => setIsAccountOpen(true)} className="flex items-center justify-center w-9 h-9 rounded-full text-[#8b949e] hover:text-[#e6edf3] hover:bg-[#161b22] transition-colors" title="設定">
                  <UserCircle size={18} />
                </button>
              </>
            )}
          </div>

          {/* 光るゲージバー（ヘッダーの高さの中に収める） */}
          {isSwipe && (
            <div className="absolute inset-x-0 bottom-0 h-[3px] bg-[#30363d]">
              {lv && (
                <div className={`absolute inset-y-0 left-0 bg-gradient-to-r ${lv.color} transition-all duration-700 ease-out`} style={{ width: `${progress}%`, boxShadow: '0 0 10px 2px rgba(167,139,250,0.6)' }} />
              )}
            </div>
          )}
        </div>

        {subTab && <BrowseSubTabs active={subTab} />}
      </div>

      <nav aria-label="メインメニュー" className="sm:hidden fixed inset-x-0 bottom-0 z-40 grid grid-cols-3 border-t border-[#30363d] bg-[#0d1117]/95 backdrop-blur pb-[env(safe-area-inset-bottom)]">
        <Link href="/swipe" className={`flex h-14 flex-col items-center justify-center gap-1 transition-colors ${isSwipe ? 'text-violet-400' : 'text-[#8b949e]'}`}>
          <Layers size={19} />
          <span className="text-[10px] font-bold">スワイプ</span>
        </Link>
        <Link href="/explore" className={`flex h-14 flex-col items-center justify-center gap-1 transition-colors ${isGrid ? 'text-violet-400' : 'text-[#8b949e]'}`}>
          <LayoutGrid size={19} />
          <span className="text-[10px] font-bold">さがす</span>
        </Link>
        <ListTab href={myPageUrl} onOpen={openMyLists} className={`flex h-14 flex-col items-center justify-center gap-1 transition-colors ${isMyLists ? 'text-violet-400' : 'text-[#8b949e]'}`}>
          <ListVideo size={19} />
          <span className="text-[10px] font-bold">リスト</span>
        </ListTab>
      </nav>

      <LikedVideosDrawer isOpen={isDrawerOpen} onClose={() => setIsDrawerOpen(false)} />
      <AccountManagementDrawer isOpen={isAccountOpen} onClose={() => setIsAccountOpen(false)} />
    </>
  );
}
