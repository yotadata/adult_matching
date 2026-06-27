'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { supabase } from '@/lib/supabase';
import { Search, Download, Trash2, Plus, RotateCcw, ChevronRight, Camera, Film, Image as ImageIcon, List, TrendingUp, Clock } from 'lucide-react';
import { resolveThumbnail } from '@/utils/thumbnail';

// ------- 型 -------
interface AdminList {
  id: string;
  title: string | null;
  list_type: string;
}

interface VideoResult {
  id: string;
  title: string;
  external_id: string | null;
  source: string;
  image_urls: string[] | null;
  thumbnail_url: string | null;
  distribution_code: string | null;
  product_released_at: string | null;
  sample_video_url: string | null;
}

interface BlackBar {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

type SortMode = 'newest' | 'fanza_rank' | 'list';

// ------- メインコンポーネント -------
export default function PostAssistantPage() {
  const [token, setToken] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [videos, setVideos] = useState<VideoResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [selectedVideo, setSelectedVideo] = useState<VideoResult | null>(null);
  const [selectedImageUrl, setSelectedImageUrl] = useState<string | null>(null);
  const [tab, setTab] = useState<'images' | 'video'>('images');
  const [sortMode, setSortMode] = useState<SortMode>('newest');
  const [adminLists, setAdminLists] = useState<AdminList[]>([]);
  const [selectedListId, setSelectedListId] = useState<string>('');

  useEffect(() => {
    supabase.auth.getSession().then(({ data: { session } }) => {
      setToken(session?.access_token ?? null);
    });
  }, []);

  // 管理者リスト取得
  useEffect(() => {
    if (!token) return;
    fetch('/api/admin/lists', { headers: { Authorization: `Bearer ${token}` } })
      .then(r => r.json())
      .then(j => setAdminLists(j.lists ?? []))
      .catch(console.error);
  }, [token]);

  const search = useCallback(async () => {
    if (!token) return;
    setSearching(true);
    try {
      const params = new URLSearchParams({ q: query, limit: '30', sort: sortMode });
      if (sortMode === 'list' && selectedListId) params.set('list_id', selectedListId);
      const res = await fetch(`/api/admin/videos?${params}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      const json = await res.json();
      setVideos(json.videos ?? []);
    } finally {
      setSearching(false);
    }
  }, [token, query, sortMode, selectedListId]);

  useEffect(() => {
    if (token) search();
  }, [token, sortMode, selectedListId]); // eslint-disable-line react-hooks/exhaustive-deps

  const selectVideo = (v: VideoResult) => {
    setSelectedVideo(v);
    setSelectedImageUrl(null);
    setTab(v.sample_video_url ? 'video' : 'images');
  };

  return (
    <div className="max-w-7xl mx-auto">
      <h1 className="text-xl font-bold text-white mb-6">投稿補助 — 画像素材作成</h1>

      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6">
        {/* 左パネル: 動画検索 */}
        <div className="flex flex-col gap-4">
          {/* ソートモード切り替え */}
          <div className="flex gap-1 rounded-lg bg-gray-800 p-1">
            {([
              { mode: 'newest', label: '最新', icon: <Clock size={11} /> },
              { mode: 'fanza_rank', label: '人気順', icon: <TrendingUp size={11} /> },
              { mode: 'list', label: 'リスト', icon: <List size={11} /> },
            ] as const).map(({ mode, label, icon }) => (
              <button
                key={mode}
                onClick={() => setSortMode(mode)}
                className={`flex-1 flex items-center justify-center gap-1 px-2 py-1.5 rounded text-xs font-medium transition-colors ${
                  sortMode === mode ? 'bg-purple-600 text-white' : 'text-gray-400 hover:text-gray-200'
                }`}
              >
                {icon}{label}
              </button>
            ))}
          </div>

          {/* リスト選択 */}
          {sortMode === 'list' && (
            <select
              value={selectedListId}
              onChange={e => setSelectedListId(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-purple-500"
            >
              <option value="">リストを選択...</option>
              {adminLists.map(l => (
                <option key={l.id} value={l.id}>
                  {l.title ?? (l.list_type === 'liked' ? 'いいねリスト' : '無題')}
                </option>
              ))}
            </select>
          )}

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

          <div className="flex flex-col gap-2 max-h-[calc(100vh-200px)] overflow-y-auto pr-1">
            {videos.map(v => (
              <button
                key={v.id}
                onClick={() => selectVideo(v)}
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
                  <div className="flex gap-2 mt-0.5">
                    {v.sample_video_url && (
                      <span className="text-[10px] text-green-400 flex items-center gap-0.5">
                        <Film size={10} /> 動画あり
                      </span>
                    )}
                    <span className="text-[11px] text-gray-600">{v.image_urls?.length ?? 0}枚</span>
                  </div>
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

              {!selectedImageUrl && (
                <>
                  {/* タブ */}
                  <div className="flex gap-1 border-b border-gray-700 pb-0">
                    {selectedVideo.sample_video_url && (
                      <button
                        onClick={() => setTab('video')}
                        className={`flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
                          tab === 'video'
                            ? 'border-purple-500 text-purple-400'
                            : 'border-transparent text-gray-500 hover:text-gray-300'
                        }`}
                      >
                        <Film size={12} /> 動画からキャプチャ
                      </button>
                    )}
                    <button
                      onClick={() => setTab('images')}
                      className={`flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
                        tab === 'images'
                          ? 'border-purple-500 text-purple-400'
                          : 'border-transparent text-gray-500 hover:text-gray-300'
                      }`}
                    >
                      <ImageIcon size={12} /> サンプル画像
                    </button>
                  </div>

                  {/* 動画キャプチャタブ */}
                  {tab === 'video' && selectedVideo.sample_video_url && (
                    <VideoCapture
                      videoUrl={selectedVideo.sample_video_url}
                      onCapture={setSelectedImageUrl}
                    />
                  )}

                  {/* 静止画タブ */}
                  {tab === 'images' && (
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
                      {(selectedVideo.image_urls ?? []).map((url, i) => {
                        // FANZA_AMATEUR: js-NNN → jp-NNN (awsimgsrc) で高画質版をエディタに渡す
                        const { primary: hiResUrl } = resolveThumbnail({
                          source: selectedVideo.source,
                          image_urls: [url],
                        });
                        const editorUrl = hiResUrl ?? url;
                        return (
                          <button
                            key={i}
                            onClick={() => setSelectedImageUrl(editorUrl)}
                            className="relative group rounded-lg overflow-hidden border border-gray-700 hover:border-purple-400 transition-colors aspect-video"
                          >
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={editorUrl} alt={`sample ${i + 1}`} className="w-full h-full object-cover" />
                            <div className="absolute inset-0 bg-black/0 group-hover:bg-black/30 transition-colors flex items-center justify-center">
                              <Plus size={20} className="text-white opacity-0 group-hover:opacity-100 transition-opacity" />
                            </div>
                            <span className="absolute bottom-1 right-1 text-[10px] text-white/70 bg-black/50 px-1 rounded">
                              {i + 1}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </>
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

// ------- 動画キャプチャ -------
function VideoCapture({ videoUrl, onCapture }: { videoUrl: string; onCapture: (dataUrl: string) => void }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [captureError, setCaptureError] = useState(false);

  const capture = () => {
    const video = videoRef.current;
    if (!video) return;
    setCaptureError(false);
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d')!.drawImage(video, 0, 0);
    try {
      canvas.toBlob(blob => {
        if (!blob) return;
        onCapture(URL.createObjectURL(blob));
      }, 'image/jpeg', 0.92);
    } catch (e) {
      // crossOrigin なしで読み込んだ動画は canvas が tainted になりキャプチャ不可
      if (e instanceof DOMException && e.name === 'SecurityError') {
        setCaptureError(true);
      }
    }
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="relative rounded-xl overflow-hidden border border-gray-700 bg-black">
        {/* eslint-disable-next-line jsx-a11y/media-has-caption */}
        <video
          ref={videoRef}
          src={videoUrl}
          controls
          className="w-full"
          preload="metadata"
        />
      </div>
      <button
        onClick={capture}
        className="flex items-center justify-center gap-2 px-4 py-2.5 bg-purple-600 hover:bg-purple-500 rounded-lg text-sm font-medium transition-colors"
      >
        <Camera size={14} /> 現在のフレームをキャプチャ
      </button>
      {captureError && (
        <p className="text-xs text-yellow-400">
          この動画はキャプチャできません（CORSポリシー）。上の「サンプル画像」タブの静止画をご利用ください。
        </p>
      )}
      <p className="text-[11px] text-gray-600">
        動画を一時停止したい場所でキャプチャボタンを押してください。
      </p>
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

  useEffect(() => {
    setImgLoaded(false);
    setBars([]);
    currentBarRef.current = null;

    const loadImage = (src: string) => {
      const img = new Image();
      img.onload = () => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        cachedImg.current = img;
        setImgLoaded(true);
      };
      img.src = src;
    };

    // blob URL（動画キャプチャ）はそのまま使える。外部URLはプロキシ経由
    if (imageUrl.startsWith('blob:')) {
      loadImage(imageUrl);
    } else if (token) {
      const proxyUrl = `/api/admin/proxy-image?url=${encodeURIComponent(imageUrl)}`;
      fetch(proxyUrl, { headers: { Authorization: `Bearer ${token}` } })
        .then(r => r.blob())
        .then(blob => {
          const objectUrl = URL.createObjectURL(blob);
          loadImage(objectUrl);
          // キャンバスにロードされたら解放
          setTimeout(() => URL.revokeObjectURL(objectUrl), 5000);
        })
        .catch(console.error);
    }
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

  useEffect(() => {
    if (imgLoaded) redraw(bars, null);
  }, [bars, imgLoaded, redraw]);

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
