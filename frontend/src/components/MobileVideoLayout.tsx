'use client';

import EntityLinks from '@/components/EntityLinks';
import CatalogLinks from '@/components/CatalogLinks';
import VideoPageLink from '@/components/VideoPageLink';
import { CardData } from '@/components/SwipeCard';
import { RefObject } from 'react';
import { Calendar, User, Tag, ChevronsLeft, Heart, List, Share2 } from 'lucide-react';
import SamplePlayer from '@/components/SamplePlayer';
import { resolveFanzaVrUrl, resolveShareUrl } from '@/lib/videoMeta';
import { resolveThumbnail } from '@/utils/thumbnail';
import { useBackgroundThumbnail } from '@/hooks/useBackgroundThumbnail';

interface MobileVideoLayoutProps {
  cardData: CardData;
  onSkip: () => void;
  onLike: () => void;
  onSamplePlay?: (card: CardData) => void;
  skipButtonRef?: RefObject<HTMLButtonElement | null>;
  likeButtonRef?: RefObject<HTMLButtonElement | null>;
  likedListButtonRef?: RefObject<HTMLButtonElement | null>;
}

const MobileVideoLayout: React.FC<MobileVideoLayoutProps> = ({ cardData, onSkip, onLike, onSamplePlay, skipButtonRef, likeButtonRef, likedListButtonRef }) => {
  const { primary: thumbPrimary, fallback: thumbFallback } = resolveThumbnail({
    source: cardData.source,
    thumbnail_url: cardData.thumbnail_url,
    image_urls: cardData.image_urls,
  });
  const thumbSrc = useBackgroundThumbnail(thumbPrimary ?? cardData.thumbnail_url, thumbFallback);

  return (
    <div className="relative flex flex-col w-full h-full">
      {/* ラッパー（グレーの次カードを下に少しだけ覗かせる） */}
      <div className="relative mx-0 mt-2 mb-[96px] min-h-0 overflow-y-auto">
        {/* 次カードのチラ見せ（背面） */}
        <div className="absolute inset-x-4 -bottom-3 h-6 rounded-2xl bg-[#21262d] shadow-md z-0 pointer-events-none" />

        {/* メインカード（白背景・角丸・影） */}
        <div className="relative z-10 bg-[#161b22] border border-[#30363d] rounded-2xl overflow-hidden shadow-xl">
          {/* 動画表示エリア（4:3） */}
          <div className="w-full p-3">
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
          </div>

        {/* テキスト情報エリア */}
          <div className="px-4 pb-4 text-[#e6edf3]">
            <h2 className="text-base sm:text-xl font-extrabold tracking-tight">{cardData.title}</h2>
          <VideoPageLink videoId={String(cardData.id)} placement="swipe_card" className="mt-1 self-start text-violet-300" />
        {cardData.product_released_at && (
          <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-2 mt-2">
            <div className="flex w-24 flex-shrink-0 items-center text-sm text-[#8b949e]">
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
            <div className="flex w-24 flex-shrink-0 items-center text-sm text-[#8b949e]">
              <User className="mr-1 h-4 w-4" />
              <span>出演:</span>
            </div>
            <div className="flex flex-wrap gap-2">
              <EntityLinks items={cardData.performers} kind="performers" placement="swipe_card" className="rounded-full bg-[#21262d] border border-[#30363d] px-2 py-1 text-[11px] font-bold text-[#c9d1d9]" />
            </div>
          </div>
        )}
        {Array.isArray(cardData.tags) && cardData.tags.length > 0 && (
          <div className="grid grid-cols-[auto_1fr] items-start gap-x-2 mt-2">
            <div className="flex w-24 flex-shrink-0 items-center text-sm text-[#8b949e]">
              <Tag className="mr-1 h-4 w-4" />
              <span>タグ:</span>
            </div>
            <div className="flex flex-wrap gap-2 my-2">
              <EntityLinks items={cardData.tags} kind="tags" placement="swipe_card" className="rounded-full bg-[#21262d] border border-[#30363d] px-2 py-1 text-[11px] font-bold text-[#c9d1d9]" />
            </div>
          </div>
        )}
          </div>
        </div>
      </div>

      {/* フッター（透明）: 3つの色ボタン＋白アイコン */}
      <div className="fixed left-0 right-0 bottom-[calc(3.5rem+env(safe-area-inset-bottom,0px))] z-50">
        <div className="mx-auto max-w-md w-full flex items-center justify-center gap-6 py-3">
          {/* スキップ (ChevronsLeft, #6C757D) */}
          <button
            onClick={onSkip}
            ref={skipButtonRef}
            className="w-16 h-16 rounded-full bg-[#21262d] border border-[#30363d] shadow-2xl drop-shadow-xl active:scale-95 transition flex items-center justify-center"
            aria-label="スキップ"
            title="スキップ"
          >
            <ChevronsLeft size={36} className="text-white" />
          </button>
          {/* Liked list */}
          <button
            onClick={() => { try { window.dispatchEvent(new Event('open-liked-drawer')); } catch {} }}
            ref={likedListButtonRef}
            className="w-12 h-12 rounded-full bg-[#21262d] border border-[#30363d] shadow-2xl drop-shadow-xl active:scale-95 transition flex items-center justify-center"
            aria-label="気になるリスト"
            title="気になるリスト"
          >
            <List size={28} className="text-white" />
          </button>
          {/* 気になる (heart, #FF6B81) */}
          <button
            onClick={onLike}
            ref={likeButtonRef}
            className="w-16 h-16 rounded-full bg-[#FF6B81] shadow-2xl drop-shadow-xl active:scale-95 transition flex items-center justify-center"
            aria-label="気になる"
            title="気になる"
          >
            <Heart size={36} className="text-white" />
          </button>
        </div>
      </div>
    </div>
  );
};

export default MobileVideoLayout;
