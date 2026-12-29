'use client';

import EntityLinks from '@/components/EntityLinks';
import CatalogLinks from '@/components/CatalogLinks';
import VideoPageLink from '@/components/VideoPageLink';
import { motion, useAnimation, PanInfo } from 'framer-motion';
import { forwardRef, useImperativeHandle } from 'react';
import { User, Tag, Calendar, Share2 } from 'lucide-react'; // アイコンをインポート
import { resolveThumbnail } from '@/utils/thumbnail';
import { useBackgroundThumbnail } from '@/hooks/useBackgroundThumbnail';
import SamplePlayer from '@/components/SamplePlayer';
import { resolveFanzaVrUrl, resolveShareUrl } from '@/lib/videoMeta';

// カードデータの型定義
export interface CardData {
  id: number;
  title: string;
  genre: string[];
  description: string;
  thumbnail_url: string; // 追加
  sampleVideoUrl?: string; // 追加: 直接再生用
  performers?: { id: string; name: string; }[]; // 追加
  tags?: { id: string; name: string; }[]; // 追加
  product_released_at?: string; // 追加: 発売日
  productUrl?: string; // 追加: 外部再生リンク
  recommendationSource?: string | null;
  recommendationScore?: number | null;
  recommendationModelVersion?: string | null;
  recommendationParams?: Record<string, unknown> | null;
  source?: string | null;
  image_urls?: string[] | null;
  isVr?: boolean;
  externalId?: string | null;
  /** 取得した時刻。端末に保存した作品の期限に使う */
  fetchedAt?: number;
}

export interface SwipeCardHandle {
  swipe: (direction: 'left' | 'right') => void;
}

interface SwipeCardProps {
  cardData: CardData;
  onSwipe: (direction: 'left' | 'right') => void;
  onDrag?: (event: MouseEvent | TouchEvent | PointerEvent, info: PanInfo) => void;
  onDragEnd?: (event: MouseEvent | TouchEvent | PointerEvent, info: PanInfo) => void;
  cardWidth: number | undefined;
  canSwipe?: boolean;
  onSamplePlay?: (card: CardData) => void;
}

const SwipeCard = forwardRef<SwipeCardHandle, SwipeCardProps>(({ cardData, onSwipe, onDrag, onDragEnd, cardWidth, canSwipe = true, onSamplePlay }, ref) => {
  const controls = useAnimation();

  const { primary: thumbPrimary, fallback: thumbFallback } = resolveThumbnail({
    source: cardData.source,
    thumbnail_url: cardData.thumbnail_url,
    image_urls: cardData.image_urls,
  });
  const thumbSrc = useBackgroundThumbnail(thumbPrimary ?? cardData.thumbnail_url, thumbFallback);

  const swipe = async (direction: 'left' | 'right') => {
    if (!canSwipe) {
      await controls.start({ x: 0 });
      return;
    }
    const swipeWidth = cardWidth || 448; // cardWidthが未定義の場合のフォールバック
    const x = direction === 'right' ? `calc(100vw + ${swipeWidth}px)` : `calc(-100vw - ${swipeWidth}px)`;
    await controls.start({ x, opacity: 0, transition: { duration: 0.6 } }); 
    onSwipe(direction);
  };

  useImperativeHandle(ref, () => ({
    swipe,
  }));

  const handleDrag = (event: MouseEvent | TouchEvent | PointerEvent, info: PanInfo) => {
    onDrag?.(event, info); // 親の onDrag を呼び出す
  };

  const handleDragEnd = (event: MouseEvent | TouchEvent | PointerEvent, info: PanInfo) => {
    if (!canSwipe) {
      controls.start({ x: 0 });
      onDragEnd?.(event, info);
      return;
    }
    if (info.offset.x > 100) {
      swipe('right');
    } else if (info.offset.x < -100) {
      swipe('left');
    } else {
      controls.start({ x: 0 });
    }
    onDragEnd?.(event, info); // 親の onDragEnd を呼び出す
  };

  

  return (
    <div className="absolute h-full" style={{ width: cardWidth ? `${cardWidth}px` : 'auto' }}>
      {/* 背面のグレー“カード”：白カードより少し小さい高さで、下側だけ少しはみ出す */}
      <div className="absolute inset-x-4 top-4 -bottom-2 bg-[#21262d] rounded-2xl shadow-md pointer-events-none z-0" />
      <motion.div 
        className="relative z-10 h-full rounded-2xl bg-[#161b22] border border-[#30363d] shadow-xl flex flex-col p-4 cursor-grab overflow-hidden"
        drag="x"
        dragConstraints={{ left: 0, right: 0 }}
        onDragStart={(event, info) => onDrag?.(event, info)} // onDragStart も追加
        onDrag={handleDrag}
        onDragEnd={handleDragEnd}
        animate={controls}
        initial={false}
        whileTap={{ cursor: "grabbing" }}
      >
      {/* 上部: 動画エリア（PC版は4:3のアスペクト比） */}
      <SamplePlayer
        key={cardData.id}
        source={cardData.source}
        externalId={cardData.externalId}
        sampleVideoUrl={cardData.sampleVideoUrl}
        poster={thumbSrc}
        className="rounded-xl"
        onPlayClick={() => onSamplePlay?.(cardData)}
        externalLink={cardData.isVr ? {
          href: resolveFanzaVrUrl({ productUrl: cardData.productUrl, externalId: cardData.externalId }),
          label: 'FANZAでサンプルを見る',
          placement: 'swipe_vr_overlay',
        } : undefined}
      />

      {/* 下部: テキスト情報エリア（残り領域にフィット） */}
      <div className="flex flex-col text-[#e6edf3] p-4 overflow-y-auto flex-1">
        <h2 className="text-lg font-extrabold tracking-tight">{cardData.title}</h2>
          <VideoPageLink videoId={String(cardData.id)} placement="swipe_card" className="mt-1 self-start text-violet-300" />
          {cardData.product_released_at && (
            <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-2 mt-2">
              <div className="flex w-18 flex-shrink-0 items-center text-sm text-[#8b949e]">
                <Calendar className="mr-1 h-4 w-4" />
                <span>発売日:</span>
              </div>
              <div className="flex flex-wrap gap-2">
                <span className="rounded-full bg-[#21262d] border border-[#30363d] px-2 py-1 text-[11px] font-bold text-[#c9d1d9]">
                  {new Date(cardData.product_released_at).toLocaleDateString('ja-JP')}
                </span>
              </div>
              <div className="flex justify-end">
                <button
                  onClick={() => {
                    try {
                      const text = cardData.title || '';
                      const url = resolveShareUrl({
                        source: cardData.source,
                        productUrl: cardData.productUrl,
                        externalId: cardData.externalId,
                        isVr: cardData.isVr,
                      }) || window.location.href;
                      const shareUrl = `https://twitter.com/intent/tweet?text=${encodeURIComponent(text)}&url=${encodeURIComponent(url)}`;
                      window.open(shareUrl, '_blank', 'noopener,noreferrer');
                    } catch {}
                  }}
                  className="w-8 h-8 flex items-center justify-center rounded-full bg-[#21262d] text-[#c9d1d9] border border-[#30363d] hover:bg-[#30363d]"
                  aria-label="Xで共有"
                  title="Xで共有"
                >
                  <Share2 size={14} />
                </button>
              </div>
            </div>
          )}
        <div className="mt-2 empty:hidden">
          <CatalogLinks videoId={String(cardData.id)} placement="swipe_card" className="rounded-full bg-violet-500/20 border border-violet-400/40 px-2 py-1 text-[11px] font-bold text-violet-200" />
        </div>
        {cardData.performers && cardData.performers.length > 0 && (
          <div className="grid grid-cols-[auto_1fr] items-start gap-x-2 mt-2">
            <div className="flex w-18 flex-shrink-0 items-center text-sm text-[#8b949e]">
              <User className="mr-1 h-4 w-4" />
              <span>出演:</span>
            </div>
            <div className="flex flex-wrap gap-2">
              <EntityLinks items={cardData.performers} kind="performers" placement="swipe_card" className="rounded-full bg-[#21262d] border border-[#30363d] px-2 py-1 text-[11px] font-bold text-[#c9d1d9]" />
            </div>
          </div>
        )}
        {cardData.tags && cardData.tags.length > 0 && (
          <div className="grid grid-cols-[auto_1fr] items-start gap-x-2 mt-2">
            {/* Grid Column 1: Label */}
            <div className="flex w-18 flex-shrink-0 items-center text-sm text-[#8b949e]">
              <Tag className="mr-1 h-4 w-4" />
              <span>タグ:</span>
            </div>
            {/* Grid Column 2: Tags container */}
            <div className="flex flex-wrap gap-2">
              <EntityLinks items={cardData.tags} kind="tags" placement="swipe_card" className="rounded-full bg-[#21262d] border border-[#30363d] px-2 py-1 text-[11px] font-bold text-[#c9d1d9]" />
            </div>
          </div>
        )}
      </div>
      </motion.div>
    </div>
  );
});

SwipeCard.displayName = "SwipeCard";

export default SwipeCard;
