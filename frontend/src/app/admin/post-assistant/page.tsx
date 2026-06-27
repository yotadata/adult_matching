'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { supabase } from '@/lib/supabase';
import { Search, Download, Trash2, Plus, RotateCcw, ChevronRight } from 'lucide-react';

// ------- 型 -------
interface VideoResult {
  id: string;
  title: string;
  external_id: string | null;
  source: string;
  image_urls: string[] | null;
  thumbnail_url: string | null;
  distribution_code: string | null;
  product_released_at: string | null;
}

interface BlackBar {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

// ------- メインコンポーネント -------
export default function PostAssistantPage() {
  const [token, setToken] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [videos, setVideos] = useState<VideoResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [selectedVideo, setSelectedVideo] = useState<VideoResult | null>(null);
  const [selectedImageUrl, setSelectedImageUrl] = useState<string | null>(null);

  useEffect(() => {
    supabase.auth.getSession().then(({ data: { session } }) => {
      setToken(session?.access_token ?? null);
    });
  }, []);

  const search = useCallback(async () => {
    if (!token) return;
    setSearching(true);
    try {
      const res = await fetch(`/api/admin/videos?q=${encodeURIComponent(query)}&limit=30`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      const json = await res.json();
      setVideos(json.videos ?? []);
    } finally {
      setSearching(false);
    }
  }, [token, query]);

  useEffect(() => {
    if (token) search();
  }, [token]); // eslint-disable-line react-hooks/exhaustive-deps

  const selectImage = (url: string) => {
    setSelectedImageUrl(url);
  };

  return (
    <div className="max-w-7xl mx-auto">
      <h1 className="text-xl font-bold text-white mb-6">投稿補助 — 画像素材作成</h1>

      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6">
        {/* 左パネル: 動画検索 */}
        <div className="flex flex-col gap-4">
          {/* 検索ボックス */}
          <div className="flex gap-2">
            <div className="relative flex-1">
              <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-500" />
              <input
                type="text"
                value={query}
                onChange={e => setQuery(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && search()}
                placeholder="タイトル・品番で検索"
                className="w-full bg-gray-800 border border-gray-700 rounded-lg pl-8 pr-3 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-purple-500"
              />
            </div>
            <button
              onClick={search}
              disabled={searching}
              className="px-4 py-2 bg-purple-600 hover:bg-purple-500 disabled:opacity-50 rounded-lg text-sm font-medium transition-colors"
            >
              {searching ? '...' : '検索'}
            </button>
          </div>

          {/* 動画リスト */}
          <div className="flex flex-col gap-2 max-h-[calc(100vh-200px)] overflow-y-auto pr-1">
            {videos.map(v => (
              <button
                key={v.id}
                onClick={() => { setSelectedVideo(v); setSelectedImageUrl(null); }}
                className={`flex gap-3 p-3 rounded-lg border text-left transition-colors ${
                  selectedVideo?.id === v.id
                    ? 'border-purple-500 bg-purple-900/30'
                    : 'border-gray-700 bg-gray-800 hover:border-gray-600'
                }`}
              >
                {v.thumbnail_url ? (
                  /* eslint-disable-next-line @next/next/no-img-element */
                  <img src={v.thumbnail_url} alt="" className="w-16 h-11 object-cover rounded flex-shrink-0" />
                ) : (
                  <div className="w-16 h-11 bg-gray-700 rounded flex-shrink-0" />
                )}
                <div className="flex-1 min-w-0">
                  <p className="text-xs text-white font-medium line-clamp-2 leading-tight">{v.title}</p>
                  <p className="text-[11px] text-gray-500 mt-0.5">{v.distribution_code ?? v.external_id ?? '—'}</p>
                  <p className="text-[11px] text-gray-600">{v.image_urls?.length ?? 0}枚</p>
                </div>
                <ChevronRight size={14} className="text-gray-600 flex-shrink-0 self-center" />
              </button>
            ))}
            {videos.length === 0 && !searching && (
              <p className="text-sm text-gray-500 text-center py-8">検索してください</p>
            )}
          </div>
        </div>

        {/* 右パネル */}
        <div className="flex flex-col gap-4">
          {selectedVideo ? (
            <>
              <p className="text-sm text-gray-300 font-medium line-clamp-1">{selectedVideo.title}</p>

              {/* サムネイルグリッド */}
              {!selectedImageUrl && (
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
                  {(selectedVideo.image_urls ?? []).map((url, i) => (
                    <button
                      key={i}
                      onClick={() => selectImage(url)}
                      className="relative group rounded-lg overflow-hidden border border-gray-700 hover:border-purple-400 transition-colors aspect-video"
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={url} alt={`sample ${i + 1}`} className="w-full h-full object-cover" />
                      <div className="absolute inset-0 bg-black/0 group-hover:bg-black/30 transition-colors flex items-center justify-center">
                        <Plus size={20} className="text-white opacity-0 group-hover:opacity-100 transition-opacity" />
                      </div>
                      <span className="absolute bottom-1 right-1 text-[10px] text-white/70 bg-black/50 px-1 rounded">
                        {i + 1}
                      </span>
                    </button>
                  ))}
                </div>
              )}

              {/* 黒帯エディタ */}
              {selectedImageUrl && (
                <ImageEditor
                  imageUrl={selectedImageUrl}
                  token={token}
                  onBack={() => setSelectedImageUrl(null)}
                />
              )}
            </>
          ) : (
            <div className="flex items-center justify-center h-64 text-gray-600 text-sm">
              左から動画を選択してください
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ------- 黒帯エディタ -------
function ImageEditor({ imageUrl, token, onBack }: { imageUrl: string; token: string | null; onBack: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const cachedImg = useRef<HTMLImageElement | null>(null);
  const drawingRef = useRef(false);
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);
  const currentBarRef = useRef<BlackBar | null>(null);
  const [bars, setBars] = useState<BlackBar[]>([]);
  const [imgLoaded, setImgLoaded] = useState(false);

  // 画像を1回だけロードしてキャッシュ（CORSを避けるためプロキシ経由）
  useEffect(() => {
    if (!token) return;
    setImgLoaded(false);
    setBars([]);
    currentBarRef.current = null;

    const proxyUrl = `/api/admin/proxy-image?url=${encodeURIComponent(imageUrl)}`;

    fetch(proxyUrl, { headers: { Authorization: `Bearer ${token}` } })
      .then(r => r.blob())
      .then(blob => {
        const objectUrl = URL.createObjectURL(blob);
        const img = new Image();
        img.onload = () => {
          const canvas = canvasRef.current;
          if (!canvas) return;
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;
          cachedImg.current = img;
          setImgLoaded(true);
          URL.revokeObjectURL(objectUrl);
        };
        img.src = objectUrl;
      })
      .catch(console.error);
  }, [imageUrl, token]);

  const redraw = useCallback((barsToRender: BlackBar[], cur: BlackBar | null) => {
    const canvas = canvasRef.current;
    const img = cachedImg.current;
    if (!canvas || !img) return;
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(img, 0, 0);
    ctx.fillStyle = '#000000';
    [...barsToRender, ...(cur ? [cur] : [])].forEach(b => {
      ctx.fillRect(b.x, b.y, b.w, b.h);
    });
  }, []);

  // barsが確定したタイミングで再描画（ドラッグ中はonMouseMoveで直接描画）
  useEffect(() => {
    if (imgLoaded) redraw(bars, null);
  }, [bars, imgLoaded, redraw]);

  // Canvas 上の座標をネイティブ解像度に変換
  const toCanvasCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const onMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pos = toCanvasCoords(e);
    drawingRef.current = true;
    dragStartRef.current = pos;
    currentBarRef.current = { id: crypto.randomUUID(), x: pos.x, y: pos.y, w: 0, h: 0 };
  };

  const onMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || !dragStartRef.current) return;
    const pos = toCanvasCoords(e);
    const ds = dragStartRef.current;
    const bar: BlackBar = {
      id: currentBarRef.current?.id ?? crypto.randomUUID(),
      x: Math.min(ds.x, pos.x),
      y: Math.min(ds.y, pos.y),
      w: Math.abs(pos.x - ds.x),
      h: Math.abs(pos.y - ds.y),
    };
    currentBarRef.current = bar;
    redraw(bars, bar);
  };

  const onMouseUp = () => {
    const cur = currentBarRef.current;
    if (cur && cur.w > 5 && cur.h > 5) {
      setBars(prev => [...prev, cur]);
    }
    drawingRef.current = false;
    dragStartRef.current = null;
    currentBarRef.current = null;
  };

  const undoLast = () => setBars(prev => prev.slice(0, -1));
  const clearAll = () => setBars([]);

  const download = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = `post_${Date.now()}.jpg`;
    link.href = canvas.toDataURL('image/jpeg', 0.92);
    link.click();
  };

  return (
    <div className="flex flex-col gap-3">
      {/* ツールバー */}
      <div className="flex items-center gap-2 flex-wrap">
        <button
          onClick={onBack}
          className="px-3 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
        >
          ← 画像選択に戻る
        </button>
        <span className="text-xs text-gray-500 ml-1">ドラッグして黒帯を追加</span>
        <div className="ml-auto flex gap-2">
          <button
            onClick={undoLast}
            disabled={bars.length === 0}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 disabled:opacity-40 rounded-lg transition-colors"
          >
            <RotateCcw size={12} /> 1つ戻す
          </button>
          <button
            onClick={clearAll}
            disabled={bars.length === 0}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 disabled:opacity-40 rounded-lg transition-colors"
          >
            <Trash2 size={12} /> 全消去
          </button>
          <button
            onClick={download}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs bg-purple-600 hover:bg-purple-500 rounded-lg transition-colors font-medium"
          >
            <Download size={12} /> ダウンロード
          </button>
        </div>
      </div>

      {/* Canvas */}
      <div
        ref={containerRef}
        className="relative rounded-xl overflow-hidden border border-gray-700 bg-black"
        style={{ cursor: 'crosshair' }}
      >
        <canvas
          ref={canvasRef}
          onMouseDown={onMouseDown}
          onMouseMove={onMouseMove}
          onMouseUp={onMouseUp}
          onMouseLeave={onMouseUp}
          style={{ width: '100%', display: 'block', userSelect: 'none' }}
        />
      </div>

      <p className="text-[11px] text-gray-600">
        黒帯: {bars.length}個 — 隠したい部分をドラッグしてください。ダウンロードはJPEG形式です。
      </p>
    </div>
  );
}
