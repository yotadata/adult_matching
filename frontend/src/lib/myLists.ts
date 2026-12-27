import { supabase } from '@/lib/supabase';

export function listPageUrl(username: unknown): string | null {
  return typeof username === 'string' && username ? `/u/${encodeURIComponent(username)}` : null;
}

// 自分のリストを開く。未ログインは登録画面、ユーザー名のないアカウントは設定（共有URLを作れる）を開く
export async function openMyLists(push: (url: string) => void) {
  const { data: { session } } = await supabase.auth.getSession();
  if (!session?.user) {
    window.dispatchEvent(new CustomEvent('open-register-modal', { detail: { reason: 'lists' } }));
    return;
  }
  const url = listPageUrl(session.user.user_metadata?.username);
  if (!url) window.dispatchEvent(new Event('open-account-drawer'));
  else if (url === window.location.pathname) window.scrollTo({ top: 0, behavior: 'smooth' });
  else push(url);
}
