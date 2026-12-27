'use client';

import { useEffect, useState, useCallback, useRef } from 'react';
import { useRouter } from 'next/navigation';
import { Search, Trash2, Loader2, Pencil, Check } from 'lucide-react';
import { supabase } from '@/lib/supabase';

interface Props {
  ownerUserId: string;
  listId: string;
  listType: 'liked' | 'custom';
  listTitle?: string | null;
  token: string;
}

export default function ListEditMode({ ownerUserId, listId, listType, listTitle, token }: Props) {
  const router = useRouter();
  const [isOwner, setIsOwner] = useState(false);
  const [editingTitle, setEditingTitle] = useState(false);
  const [title, setTitle] = useState(listTitle ?? '');
  const [savingTitle, setSavingTitle] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    supabase.auth.getUser().then(({ data: { user } }) => {
      setIsOwner(!!user && user.id === ownerUserId);
    });
  }, [ownerUserId]);

  const startEditTitle = useCallback(() => {
    setEditingTitle(true);
    setTimeout(() => inputRef.current?.focus(), 0);
  }, []);

  const saveTitle = useCallback(async () => {
    if (!title.trim()) return;
    setSavingTitle(true);
    const { error } = await supabase
      .from('public_lists')
      .update({ title: title.trim() })
      .eq('id', listId);
    setSavingTitle(false);
    if (error) { alert('保存に失敗しました: ' + error.message); return; }
    setEditingTitle(false);
    router.refresh();
  }, [title, listId, router]);

  if (!isOwner || listType !== 'custom') return null;

  const exploreUrl = `/explore?add_to_list=${listId}&list_title=${encodeURIComponent(title || 'リスト')}&return_url=${encodeURIComponent(`/list/${token}`)}`;

  return (
    <div className="mb-6 rounded-xl border border-violet-500/40 bg-violet-500/10 px-4 py-3 space-y-2.5">
      <div className="flex items-center justify-between gap-3">
        <span className="text-xs text-violet-300 font-semibold">編集モード</span>
        <button
          onClick={() => router.push(exploreUrl)}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-xs font-bold transition-colors"
        >
          <Search size={13} />
          動画を追加
        </button>
      </div>

      {/* リスト名編集 */}
      <div className="flex items-center gap-2">
        <span className="text-[10px] text-violet-400/70 font-semibold shrink-0">リスト名</span>
        {editingTitle ? (
          <>
            <input
              ref={inputRef}
              value={title}
              onChange={e => setTitle(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Enter' && !e.nativeEvent.isComposing) saveTitle();
                if (e.key === 'Escape') { setEditingTitle(false); setTitle(listTitle ?? ''); }
              }}
              className="flex-1 text-xs text-[#e6edf3] bg-[#0d1117] border border-violet-500/50 rounded px-2 py-1 outline-none min-w-0"
              placeholder="リスト名を入力"
            />
            <button
              onClick={saveTitle}
              disabled={savingTitle || !title.trim()}
              className="flex items-center justify-center w-6 h-6 rounded bg-violet-600 hover:bg-violet-500 text-white transition-colors disabled:opacity-50 shrink-0"
            >
              {savingTitle ? <Loader2 size={11} className="animate-spin" /> : <Check size={11} />}
            </button>
          </>
        ) : (
          <button
            onClick={startEditTitle}
            className="flex items-center gap-1.5 text-xs text-[#8b949e] hover:text-[#e6edf3] transition-colors min-w-0"
          >
            <span className="truncate max-w-[200px]">{title || '（未設定）'}</span>
            <Pencil size={10} className="shrink-0 text-violet-400/60" />
          </button>
        )}
      </div>
    </div>
  );
}

export function VideoDeleteButton({
  ownerUserId,
  listId,
  videoId,
}: {
  ownerUserId: string;
  listId: string;
  videoId: string;
}) {
  const router = useRouter();
  const [isOwner, setIsOwner] = useState(false);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    supabase.auth.getUser().then(({ data: { user } }) => {
      setIsOwner(!!user && user.id === ownerUserId);
    });
  }, [ownerUserId]);

  const handleDelete = useCallback(async (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDeleting(true);
    const { error } = await supabase
      .from('public_list_videos')
      .delete()
      .eq('list_id', listId)
      .eq('video_id', videoId);
    if (error) { alert('削除に失敗しました: ' + error.message); setDeleting(false); return; }
    router.refresh();
  }, [listId, videoId, router]);

  if (!isOwner) return null;

  return (
    <button
      onClick={handleDelete}
      disabled={deleting}
      className="absolute top-1.5 right-1.5 flex items-center justify-center w-7 h-7 rounded-lg bg-black/60 backdrop-blur hover:bg-red-500/80 text-white transition-colors opacity-0 group-hover:opacity-100 disabled:opacity-60 shadow"
      aria-label="リストから削除"
    >
      {deleting ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />}
    </button>
  );
}
