'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import Link from 'next/link';

export default function AdminLayout({ children }: { children: React.ReactNode }) {
  const router = useRouter();
  const [checking, setChecking] = useState(true);
  const [allowed, setAllowed] = useState(false);

  useEffect(() => {
    (async () => {
      const { data: { session } } = await supabase.auth.getSession();
      if (!session) {
        router.replace('/');
        return;
      }
      const res = await fetch('/api/admin/check', {
        headers: { Authorization: `Bearer ${session.access_token}` },
      });
      const json = await res.json();
      if (!json.isAdmin) {
        router.replace('/');
        return;
      }
      setAllowed(true);
      setChecking(false);
    })();
  }, [router]);

  if (checking) {
    return (
      <div className="min-h-screen bg-gray-950 flex items-center justify-center">
        <div className="text-gray-400 text-sm">認証確認中...</div>
      </div>
    );
  }

  if (!allowed) return null;

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100">
      <nav className="border-b border-gray-800 bg-gray-900 px-6 py-3 flex items-center gap-6">
        <span className="font-bold text-purple-400 text-sm tracking-widest uppercase">Admin</span>
        <Link href="/admin" className="text-sm text-gray-400 hover:text-white transition-colors">
          ダッシュボード
        </Link>
        <Link href="/admin/post-assistant" className="text-sm text-gray-400 hover:text-white transition-colors">
          投稿補助
        </Link>
        <Link href="/" className="ml-auto text-xs text-gray-600 hover:text-gray-400 transition-colors">
          ← サイトへ戻る
        </Link>
      </nav>
      <main className="p-6">{children}</main>
    </div>
  );
}
