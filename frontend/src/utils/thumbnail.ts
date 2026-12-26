/**
 * pics.dmm.co.jp の js-NNN URL を awsimgsrc の大サイズ jp-NNN URL に変換する。
 */
function toAmateurLargeUrl(jsUrl: string): string {
  return jsUrl
    .replace('pics.dmm.co.jp/', 'awsimgsrc.dmm.co.jp/pics_dig/')
    .replace('js-', 'jp-')
    + '?q=85';
}

/**
 * FANZA_AMATEUR の thumbnail_url（jm.jpg）を jp-001.jpg（大サイズ）に変換する。
 * image_urls が未取得の場合のフォールバック。
 */
function amateurThumbToLarge(thumbnailUrl: string): string {
  // gerk657jm.jpg → gerk657jp-001.jpg
  return thumbnailUrl.replace(/([^/]+)jm\.jpg$/, '$1jp-001.jpg');
}

/**
 * 動画データから表示用サムネイルURLを返す。
 * FANZA_AMATEUR は thumbnail_url が now_printing にリダイレクトされるケースが多いため、
 * image_urls[0] から生成した大サイズ（jp）URLを primary、元の js URL を fallback として返す。
 * image_urls が null の場合は thumbnail_url の jm→jp-001 変換を試みる。
 */
export function resolveThumbnail(params: {
  source?: string | null;
  thumbnail_url?: string | null;
  image_urls?: string[] | null;
}): { primary: string | null; fallback: string | null } {
  const { source, thumbnail_url, image_urls } = params;

  if (source === 'FANZA_AMATEUR') {
    if (image_urls?.[0]) {
      const jsUrl = image_urls[0];
      return {
        primary: toAmateurLargeUrl(jsUrl),
        // thumbnail_url (jm.jpg) を最終フォールバックとして使う。
        // js-001.jpg はサンプル画像がない動画では実在しないため使わない。
        fallback: thumbnail_url ?? jsUrl,
      };
    }
    // image_urls が未取得の場合、thumbnail_url の jm→jp-001 変換を試みる
    if (thumbnail_url?.includes('jm.jpg')) {
      return {
        primary: amateurThumbToLarge(thumbnail_url),
        fallback: thumbnail_url,
      };
    }
  }

  return { primary: thumbnail_url ?? null, fallback: null };
}

/**
 * DMM は存在しない画像を NOW PRINTING 画像（90x122）へリダイレクトするため onError が発火しない。
 * next/image の naturalWidth は表示幅に応じて縮むので、縦横比と小ささで判定する。
 */
export function isNowPrinting(naturalWidth: number, naturalHeight: number): boolean {
  if (!naturalWidth || !naturalHeight || naturalWidth > 90) return false;
  return Math.abs(naturalWidth / naturalHeight - 90 / 122) < 0.02;
}

type ProbeImage = {
  onload: ((event: Event) => void) | null;
  onerror: OnErrorEventHandler;
  src: string;
  naturalWidth: number;
  naturalHeight: number;
};

/**
 * 背景画像には onLoad / onError が無いので、同じ URL を Image で読み込んで判定する。
 * NOW PRINTING か読み込み失敗なら onUnusable を呼ぶ。戻り値は監視の解除。
 */
export function watchThumbnail(
  url: string,
  onUnusable: () => void,
  createImage: () => ProbeImage = () => new window.Image(),
): () => void {
  const img = createImage();
  img.onload = () => {
    if (isNowPrinting(img.naturalWidth, img.naturalHeight)) onUnusable();
  };
  img.onerror = () => onUnusable();
  img.src = url;
  return () => {
    img.onload = null;
    img.onerror = null;
  };
}

/**
 * パッケージのジャケット画像（裏表紙と表紙が横に並んだもの）か。表紙は右側にある。
 * 素人作品の画像は写真そのものなので、縦横比が近くても対象にしない。
 */
export function isJacket(source: string | null | undefined, naturalWidth: number, naturalHeight: number): boolean {
  if (source === 'FANZA_AMATEUR' || !naturalWidth || !naturalHeight) return false;
  const ratio = naturalWidth / naturalHeight;
  return ratio > 1.4 && ratio < 1.62;
}
