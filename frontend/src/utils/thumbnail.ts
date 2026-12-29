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

/** primary が使えないときの予備。配列なら先頭から順に試す。 */
export type ThumbnailFallback = string | string[] | null;

/** primary と予備を、試す順に重複なく並べる。 */
export function thumbnailChain(primary: string | null, fallback: ThumbnailFallback): string[] {
  return [...new Set([primary, ...[fallback].flat()].filter((url): url is string => !!url))];
}

/**
 * FANZA_AMATEUR の一覧用画像（jm.jpg、100px四方）の前に、大きい jp.jpg（300px四方）を試す。
 * サンプル画像がない作品は jp-001.jpg が実在しないため、これがないと 100px の画像が引き伸ばされる。
 */
function amateurFallback(thumbnailUrl: string): ThumbnailFallback {
  if (!/jm\.jpg$/.test(thumbnailUrl)) return thumbnailUrl;
  return [thumbnailUrl.replace(/jm\.jpg$/, 'jp.jpg'), thumbnailUrl];
}

/**
 * MGS のジャケット（pb_e_）は半分ほどがタイトル面なので、サンプル画像1枚目（cap_e_0_）を使う。
 * サンプルが無い作品は 403 になるため、ジャケットを予備にする。それ以外の URL は null。
 */
function mgsSampleFor(url: string): string | null {
  const match = url.match(/^(https:\/\/image\.mgstage\.com\/images\/.+\/)pb_e_([^/]+\.jpg)$/);
  return match ? `${match[1]}cap_e_0_${match[2]}` : null;
}

/**
 * 動画データから表示用サムネイルURLを返す。
 * FANZA_AMATEUR は thumbnail_url が now_printing にリダイレクトされるケースが多いため、
 * image_urls[0] から生成した大サイズ（jp）URLを primary、thumbnail_url 由来の画像を fallback として返す。
 * image_urls が null の場合は thumbnail_url の jm→jp-001 変換を試みる。
 */
export function resolveThumbnail(params: {
  source?: string | null;
  thumbnail_url?: string | null;
  image_urls?: string[] | null;
}): { primary: string | null; fallback: ThumbnailFallback } {
  const { source, thumbnail_url, image_urls } = params;

  if (source === 'FANZA_AMATEUR') {
    if (image_urls?.[0]) {
      const jsUrl = image_urls[0];
      return {
        primary: toAmateurLargeUrl(jsUrl),
        // thumbnail_url 由来の画像を最終フォールバックとして使う。
        // js-001.jpg はサンプル画像がない動画では実在しないため使わない。
        fallback: thumbnail_url ? amateurFallback(thumbnail_url) : jsUrl,
      };
    }
    // image_urls が未取得の場合、thumbnail_url の jm→jp-001 変換を試みる
    if (thumbnail_url?.includes('jm.jpg')) {
      return {
        primary: amateurThumbToLarge(thumbnail_url),
        fallback: amateurFallback(thumbnail_url),
      };
    }
  }

  const mgsSample = thumbnail_url ? mgsSampleFor(thumbnail_url) : null;
  if (mgsSample) return { primary: mgsSample, fallback: thumbnail_url ?? null };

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
 * DMM のパッケージ画像（pl.jpg / ps.jpg）に対応するサンプル画像1枚目の URL。それ以外の画像は null。
 */
export function sampleImageFor(url: string): string | null {
  const match = url.match(/^(https:\/\/pics\.dmm\.co\.jp\/digital\/video\/([^/]+)\/)\2p[ls]\.jpg$/);
  return match ? `${match[1]}${match[2]}jp-1.jpg` : null;
}

/**
 * 表示した画像が縦長のパッケージなら、サンプル画像が横長で読めたときだけ onFound に渡す。
 * サンプルが無い作品は縦長か正方形の NOW PRINTING が返るので、横長かどうかで除外できる。
 * 横長の枠で使う前提。戻り値は監視の解除。
 */
export function watchLandscapeSample(
  url: string,
  width: number,
  height: number,
  onFound: (sampleUrl: string) => void,
  createImage: () => ProbeImage = () => new window.Image(),
): () => void {
  const sample = sampleImageFor(url);
  // ほぼ正方形の画像は差し替えない
  if (!sample || !width || height <= width * 1.1) return () => {};
  const img = createImage();
  img.onload = () => {
    if (img.naturalWidth > img.naturalHeight) onFound(sample);
  };
  img.src = sample;
  return () => {
    img.onload = null;
  };
}

/**
 * FANZA（DMM）の画像か。Vercel の画像変換の費用を抑えるため、next/image では変換せずに直接表示する。
 */
export function isFanzaImage(url: string): boolean {
  return /^https:\/\/(pics|awsimgsrc)\.dmm\.co\.jp\//.test(url);
}
