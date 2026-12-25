'use client';

import { useEffect, useRef, useState } from 'react';
import { Play } from 'lucide-react';
import { reportMediaError } from '@/lib/mediaError';
import { resolvePreview } from '@/lib/videoMeta';

interface Props {
  source?: string | null;
  externalId?: string | null;
  sampleVideoUrl?: string | null;
  /** 再生前と再生できないときに敷く画像 */
  poster?: string | null;
  /** iframe の読み込み後、再生前の画像を外すまでの待ち時間 */
  overlayDelayMs?: number;
}

/** 一覧のモーダルで使うサンプルプレイヤー（4:3）。作品ごとに key を付けて使う。 */
export default function SamplePlayer({ source, externalId, sampleVideoUrl, poster, overlayDelayMs = 700 }: Props) {
  const [started, setStarted] = useState(false);
  const [failed, setFailed] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const preview = resolvePreview({ source, externalId, sampleVideoUrl });
  const background = {
    backgroundImage: poster ? `url(${poster})` : undefined,
    backgroundColor: poster ? undefined : '#1f2937',
  };

  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  return (
    <div className="relative w-full aspect-[4/3] bg-black/90 flex items-center justify-center rounded-t-2xl overflow-hidden">
      {!preview || failed ? (
        <div className="absolute inset-0 w-full h-full bg-contain bg-no-repeat bg-center flex items-center justify-center" style={background}>
          <div className="absolute inset-0 bg-black/60" />
          <span className="relative z-10 text-white/90 text-sm font-bold">
            {failed ? 'サンプル動画を再生できません' : 'サンプル動画はありません'}
          </span>
        </div>
      ) : (
        <>
          {!started && (
            <div
              data-testid="sample-overlay"
              className="absolute inset-0 w-full h-full bg-contain bg-no-repeat bg-center flex items-center justify-center z-10 cursor-pointer"
              style={background}
              onClick={() => setStarted(true)}
            >
              <div className="absolute inset-0 bg-black/40 flex items-center justify-center">
                <Play className="text-white w-16 h-16 opacity-80" fill="white" />
              </div>
              {preview.type === 'iframe' && (
                <div className="absolute bottom-2 left-1/2 -translate-x-1/2 text-[10px] text-white/80 bg-black/40 px-2 py-0.5 rounded whitespace-nowrap">
                  注: 再生には最大2回のクリックが必要な場合があります
                </div>
              )}
            </div>
          )}
          {preview.type === 'mp4' ? (
            <video
              src={preview.url}
              controls
              autoPlay
              playsInline
              onCanPlay={() => setStarted(true)}
              onError={() => { reportMediaError('video', preview.url, source); setFailed(true); }}
              className="absolute top-0 left-0 w-full h-full bg-black"
            />
          ) : (
            <iframe
              scrolling="no"
              referrerPolicy="no-referrer"
              src={preview.url}
              title="サンプル動画"
              frameBorder="0"
              allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share; fullscreen"
              loading="eager"
              onLoad={() => {
                if (timer.current) clearTimeout(timer.current);
                timer.current = setTimeout(() => setStarted(true), overlayDelayMs);
              }}
              className="absolute top-0 left-0 w-full h-full overflow-hidden"
            />
          )}
        </>
      )}
    </div>
  );
}
