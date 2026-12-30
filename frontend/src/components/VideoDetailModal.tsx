'use client';

import EntityLinks from '@/components/EntityLinks';
import CatalogLinks from '@/components/CatalogLinks';
import VideoPageLink from '@/components/VideoPageLink';
import { Dialog, Transition } from '@headlessui/react';
import { Fragment, useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { supabase } from '@/lib/supabase';
import Link from 'next/link';
import { isUpcomingRelease, resolveEmbedUrl, priceDisplay } from '@/lib/videoMeta';
import { trackEvent } from '@/lib/analytics';

type Performer = { id: string; name: string };
type Tag = { id: string; name: string };

type VideoRow = {
  id: string;
  external_id: string;
  source?: string | null;
  title: string;
  description?: string | null;
  thumbnail_url?: string | null;
  sample_video_url?: string | null;
  product_url?: string | null;
  affiliate_url?: string | null;
  price?: number | null;
  product_released_at?: string | null;
  director?: string | null;
  series?: string | null;
  maker?: string | null;
  label?: string | null;
};

export default function VideoDetailModal({ isOpen, onClose, videoId }: { isOpen: boolean; onClose: () => void; videoId: string | null; }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [video, setVideo] = useState<VideoRow | null>(null);
  const [performers, setPerformers] = useState<Performer[]>([]);
  const [tags, setTags] = useState<Tag[]>([]);

  useEffect(() => {
    if (!isOpen || !videoId) return;
    const run = async () => {
      setLoading(true);
      setError(null);
      try {
        const { data: v, error: ve } = await supabase
          .from('videos')
          .select('*')
          .eq('id', videoId)
          .maybeSingle();
        if (ve) throw ve;
        if (!v) {
          setError('見つかりませんでした');
          return;
        }
        const [{ data: perf }, { data: tg }] = await Promise.all([
          supabase.from('video_performers').select('performers(id, name)').eq('video_id', videoId),
          supabase.from('video_tags').select('tags(id, name)').eq('video_id', videoId),
        ]);
        const resolvedProductUrl = (v as VideoRow).affiliate_url ?? (v as VideoRow).product_url ?? null;
        setVideo({ ...(v as VideoRow), product_url: resolvedProductUrl });
        const perfRows = ((perf || []) as { performers: Performer | Performer[] | null }[]);
        setPerformers(
          perfRows.flatMap(r => {
            const p = r.performers;
            if (Array.isArray(p)) return p.filter(Boolean);
            return p ? [p] : [];
          })
        );
        const tagRows = ((tg || []) as { tags: Tag | Tag[] | null }[]);
        setTags(
          tagRows.flatMap(r => {
            const t = r.tags;
            if (Array.isArray(t)) return t.filter(Boolean);
            return t ? [t] : [];
          })
        );
      } catch (e: unknown) {
        let message = '読み込みに失敗しました';
        if (typeof e === 'string') message = e;
        else if (e && typeof e === 'object' && 'message' in e && typeof (e as { message?: unknown }).message === 'string') {
          message = (e as { message: string }).message;
        }
        setError(message);
      } finally {
        setLoading(false);
      }
    };
    run();
  }, [isOpen, videoId]);

  const embed = video ? resolveEmbedUrl({
    source: video.source,
    externalId: video.external_id,
    sampleVideoUrl: video.sample_video_url,
  }) : null;

  return (
    <Transition appear show={isOpen} as={Fragment}>
      <Dialog as="div" className="relative z-[60]" onClose={onClose}>
        <Transition.Child as={Fragment} enter="ease-out duration-200" enterFrom="opacity-0" enterTo="opacity-100" leave="ease-in duration-150" leaveFrom="opacity-100" leaveTo="opacity-0">
          <div className="fixed inset-0 bg-black/50" />
        </Transition.Child>
        <div className="fixed inset-0 overflow-y-auto p-4">
          <div className="mx-auto w-full max-w-4xl">
            <Transition.Child as={Fragment} enter="ease-out duration-200" enterFrom="opacity-0 scale-95" enterTo="opacity-100 scale-100" leave="ease-in duration-150" leaveFrom="opacity-100 scale-100" leaveTo="opacity-0 scale-95">
              <Dialog.Panel className="relative bg-white rounded-2xl shadow-2xl overflow-hidden">
                <button onClick={onClose} className="absolute top-3 right-3 text-gray-600 hover:text-gray-900" aria-label="閉じる">
                  <X size={22} />
                </button>
                <div className="w-full bg-black relative" style={{ paddingBottom: '56%' }}>
                  {embed?.type === 'mp4' ? (
                    <video
                      src={embed.url}
                      controls
                      autoPlay
                      playsInline
                      className="absolute inset-0 w-full h-full"
                    />
                  ) : embed?.type === 'iframe' ? (
                    <iframe
                      src={embed.url}
                      title="Embedded Video Player"
                      frameBorder="0"
                      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share; fullscreen"
                      loading="eager"
                      className="absolute inset-0 w-full h-full"
                    />
                  ) : null}
                </div>
                <div className="p-4">
                  {loading ? (
                    <div className="py-6 text-center text-gray-500">読み込み中...</div>
                  ) : error ? (
                    <div className="py-6 text-center text-red-600">{error}</div>
                  ) : video ? (
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                      <div className="sm:col-span-2 space-y-3">
                        <h2 className="text-lg font-bold">{video.title}</h2>
                        <VideoPageLink videoId={video.id} placement="video_modal" className="text-violet-600" />
                        {video.product_released_at && (
                          <div className="text-sm text-gray-600 flex items-center gap-2 flex-wrap">
                            <span>発売日: {new Date(video.product_released_at).toLocaleDateString('ja-JP')}</span>
                            {isUpcomingRelease(video.product_released_at) ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-amber-100/80 border border-amber-200 px-2 py-0.5 text-xs text-amber-700">
                                予約作品
                              </span>
                            ) : null}
                          </div>
                        )}
                        {typeof video.price === 'number' && (
                          <div className="text-sm text-gray-600">{priceDisplay(video.price, video.source, '￥').label}: {priceDisplay(video.price, video.source, '￥').value}</div>
                        )}
                        {video.description && (
                          <p className="text-sm text-gray-700 whitespace-pre-wrap">{video.description}</p>
                        )}
                        <CatalogLinks videoId={video.id} placement="video_modal" className="px-2 py-0.5 rounded-full bg-violet-600 text-white text-xs font-bold" />
                        {performers.length > 0 && (
                          <div className="text-sm">
                            <div className="text-gray-600 mb-1">出演:</div>
                            <div className="flex flex-wrap gap-2">
                              <EntityLinks items={performers} kind="performers" placement="video_modal" className="px-2 py-0.5 rounded-full bg-pink-300 text-white text-xs font-bold" />
                            </div>
                          </div>
                        )}
                        {tags.length > 0 && (
                          <div className="text-sm">
                            <div className="text-gray-600 mb-1">タグ:</div>
                            <div className="flex flex-wrap gap-2">
                              <EntityLinks items={tags} kind="tags" placement="video_modal" className="px-2 py-0.5 rounded-full bg-purple-300 text-white text-xs font-bold" />
                            </div>
                          </div>
                        )}
                      </div>
                      <div>
                        <div className="border rounded-lg p-3">
                          <Link
                            data-aff-placement="video_modal_main"
                            href={video.product_url || '#'}
                            target="_blank"
                            onClick={() => trackEvent('fanza_link_click', { video_id: video.id, source: 'modal' })}
                            className="block w-full text-center bg-amber-500 text-white font-bold rounded-lg py-2"
                          >
                            本編を見る
                          </Link>
                        </div>
                      </div>
                    </div>
                  ) : null}
                </div>
              </Dialog.Panel>
            </Transition.Child>
          </div>
        </div>
      </Dialog>
    </Transition>
  );
}
