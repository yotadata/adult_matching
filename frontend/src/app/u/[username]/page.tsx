import CreateListButton from '@/components/CreateListButton';
import { Metadata } from 'next';
import { notFound } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import { isIndexable, profileVideoCount } from '@/lib/indexing.mjs';
import SimilarCurators, { type SimilarCurator } from '@/components/SimilarCurators';
import UserListsClient, { type ListItem } from './UserListsEditMode';

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? 'https://www.seihekilab.com';

type UserListsData = {
  user_id: string;
  display_name: string;
  username: string;
  avatar_url: string | null;
  bio: string | null;
  x_url: string | null;
  lists: ListItem[];
};

async function fetchUserLists(username: string): Promise<UserListsData | null> {
  const { data, error } = await supabase.rpc('get_user_public_lists', {
    p_username: username,
  });
  // 取得の失敗は 404 にせず 5xx にする（存在する URL が索引から外れないように）
  if (error) throw new Error(`get_user_public_lists failed: ${error.message}`);
  if (!data || data.error === 'not_found') return null;
  return data as UserListsData;
}

export async function generateMetadata(
  { params }: { params: Promise<{ username: string }> }
): Promise<Metadata> {
  const { username } = await params;
  const data = await fetchUserLists(username);
  if (!data) return { title: { absolute: 'ユーザーが見つかりません | 性癖ラボ' } };

  const description = data.bio
    ? `${data.bio} | ${data.lists.length}件のリスト`
    : `${data.display_name}が作成した${data.lists.length}件のリスト`;
  const ogImage = data.avatar_url ?? data.lists[0]?.thumbnails?.[0] ?? null;

  return {
    title: { absolute: `${data.display_name}のリスト一覧 | 性癖ラボ` },
    description,
    alternates: { canonical: `${SITE_URL}/u/${encodeURIComponent(data.username)}` },
    openGraph: {
      title: `${data.display_name}のリスト一覧 | 性癖ラボ`,
      description,
      url: `${SITE_URL}/u/${username}`,
      siteName: '性癖ラボ',
      type: 'profile',
      ...(ogImage ? { images: [{ url: ogImage, width: 400, height: 400, alt: data.display_name }] } : {}),
    },
    twitter: {
      card: ogImage ? 'summary' : 'summary',
      title: `${data.display_name}のリスト一覧 | 性癖ラボ`,
      description,
      ...(ogImage ? { images: [ogImage] } : {}),
    },
    // 作品が少ないプロフィールは中身が薄いので索引させない
    robots: { index: isIndexable(profileVideoCount(data.lists)), follow: true },
  };
}

export default async function UserListsPage(
  { params }: { params: Promise<{ username: string }> }
) {
  const { username } = await params;
  const data = await fetchUserLists(username);
  if (!data) notFound();

  // 取得に失敗してもページは表示する
  const { data: similar } = await supabase.rpc('get_similar_curators', { p_username: username });

  const totalLikes = data.lists.reduce((sum, l) => sum + (l.like_count ?? 0), 0);

  return (
    <div className="min-h-page bg-[#0d1117] text-[#e6edf3]">
      <div className="max-w-4xl mx-auto px-4 py-10">

        {/* ヘッダー（キュレータープロフィール） */}
        <div className="mb-8 flex items-start gap-4">
          {/* アバター */}
          <div className="shrink-0">
            {data.avatar_url ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={data.avatar_url}
                alt={data.display_name}
                className="w-16 h-16 rounded-full object-cover border-2 border-violet-500/40"
              />
            ) : (
              <div className="w-16 h-16 rounded-full bg-violet-500/20 border-2 border-violet-500/30 flex items-center justify-center text-2xl font-black text-violet-400">
                {data.display_name?.charAt(0) ?? '?'}
              </div>
            )}
          </div>
          <div className="min-w-0">
            <h1 className="text-2xl font-black text-[#e6edf3] mb-0.5">
              <span className="text-violet-400">{data.display_name}</span>
            </h1>
            <p className="text-xs text-[#8b949e] mb-1">@{data.username}</p>
            {data.bio && (
              <p className="text-sm text-[#8b949e] leading-relaxed mb-2 whitespace-pre-wrap">{data.bio}</p>
            )}
            <div className="flex items-center gap-3 flex-wrap">
              <p className="text-xs text-[#8b949e]">{data.lists.length}件のリスト ・ いいね{totalLikes}</p>
              {data.x_url && (
                <a
                  href={data.x_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-1 text-xs text-[#8b949e] hover:text-[#8b949e] transition-colors"
                >
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-4.714-6.231-5.401 6.231H2.744l7.73-8.835L1.254 2.25H8.08l4.258 5.63 5.906-5.63zm-1.161 17.52h1.833L7.084 4.126H5.117z"/>
                  </svg>
                  X（旧Twitter）
                </a>
              )}
            </div>
          </div>
        </div>

        {/* リスト一覧（編集モード対応クライアントコンポーネント） */}
        <UserListsClient
          ownerUserId={data.user_id}
          username={username}
          displayName={data.display_name}
          initialLists={data.lists}
        />

        <SimilarCurators
          ownerUserId={data.user_id}
          ownerName={data.display_name || username}
          curators={(similar ?? []) as SimilarCurator[]}
        />

        {/* フッター */}
        <div className="mt-12 pt-6 border-t border-[#21262d] text-center">
          <p className="text-sm text-[#8b949e] mb-3">このリストは性癖ラボで作成されました</p>
          <CreateListButton className="inline-block px-6 py-2.5 rounded-full bg-violet-600 hover:bg-violet-500 text-white text-sm font-bold transition-colors">
            自分のリストを作る
          </CreateListButton>
        </div>
      </div>
    </div>
  );
}
