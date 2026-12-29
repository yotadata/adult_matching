// 作品詳細に出す品番。仕様: docs/features/product_code.md

// 効果を比べるため、品番を出すのは作品の半分だけ。割り当ては ID で固定し、途中で変えない
export function showsProductCode(videoId: string): boolean {
  return parseInt(videoId[0], 16) % 2 === 0;
}

// MGS の maker_code は作品ページの「品番」欄の値。変換せず、品番の形のものだけ出す
const MGS_CODE = /^[0-9]*[A-Z][0-9A-Z]*(-[0-9A-Z]+){1,2}$/;

// stored は video_identifiers のメーカー品番（DVD）。公式サイトはハイフンなしで書くので、表示では英字と数字の間に足す
export function productCodeFor(
  video: { id: string; source: string | null; maker_code: string | null },
  stored: string | null,
): string | null {
  if (!showsProductCode(video.id)) return null;
  if (video.source !== 'mgs') return stored && stored.replace(/^([A-Z]+)([0-9]+)$/, '$1-$2');
  return video.maker_code && MGS_CODE.test(video.maker_code) ? video.maker_code : null;
}

// 作品名がすでに同じ品番を含むか。全角、ハイフンの有無、数字部のゼロ埋めの違いは同じとみなす
export function titleHasCode(title: string, code: string): boolean {
  const parts = code.split('-');
  const body = parts.map(p => (/^[0-9]+$/.test(p) ? `0*${Number(p)}` : p)).join('[-‐－ ]?');
  // 300MIUM のように数字で始まる品番は、前に数字が続くものを別の番号とみなす
  const before = /^[0-9]/.test(code) ? '[0-9A-Z]' : '[A-Z]';
  const after = /^[0-9]+$/.test(parts[parts.length - 1]) ? '[0-9]' : '[0-9A-Z]';
  return new RegExp(`(?<!${before})${body}(?!${after})`).test(title.normalize('NFKC').toUpperCase());
}

export function titleWithCode(title: string, code: string | null): string {
  return code && !titleHasCode(title, code) ? `${code} ${title}` : title;
}
