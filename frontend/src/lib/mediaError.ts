import * as Sentry from '@sentry/nextjs';

const reported = new Set<string>();

/**
 * 画像・動画が代替表示に落ちたことを Sentry に記録する。
 * 送信量を抑えるため、同じ種類と配信元の組み合わせはページ読み込みごとに1回だけ。
 */
export function reportMediaError(kind: 'image' | 'video', url: string, source?: string | null) {
  let host = 'unknown';
  try {
    host = new URL(url).host;
  } catch {
    /* 相対URLなど */
  }
  const key = `${kind}:${host}`;
  if (reported.has(key)) return;
  reported.add(key);
  Sentry.captureMessage('media_load_failed', {
    level: 'warning',
    tags: { media_kind: kind, media_host: host, video_source: source ?? 'unknown' },
    extra: { url },
  });
}
