// 作品詳細に出す品番。仕様: docs/features/product_code.md

// 効果を比べるため、品番を出すのは作品の半分だけ。割り当ては ID で固定し、途中で変えない
export function showsProductCode(videoId: string): boolean {
  return parseInt(videoId[0], 16) % 2 === 0;
}

// MGS の maker_code は作品ページの「品番」欄の値。変換せず、品番の形のものだけ出す
const MGS_CODE = /^[0-9]*[A-Z][0-9A-Z]*(-[0-9A-Z]+){1,2}$/;

export type ProductCode = {
  code: string; // title の先頭と「品番」に出す
  mgsCode: string | null; // code が MGS の品番欄の値から先頭の数字を除いた形のとき、元の値
};

// read は DB の video_display_code が返す値。FANZA は公式の品番か配信品番から読んだもの、
// MGS は先頭の数字を除いた形が FANZA の同じ作品にあるときだけ返る
export function productCodeFor(
  video: { id: string; source: string | null; maker_code: string | null },
  read: string | null,
): ProductCode | null {
  if (!showsProductCode(video.id)) return null;
  if (video.source !== 'mgs') return read ? { code: read, mgsCode: null } : null;
  const own = video.maker_code && MGS_CODE.test(video.maker_code) ? video.maker_code : null;
  if (!own) return null;
  return read && read !== own ? { code: read, mgsCode: own } : { code: own, mgsCode: null };
}

// 説明文に出す形
export function productCodeText(found: ProductCode): string {
  return found.mgsCode ? `${found.code}（MGS品番: ${found.mgsCode}）` : found.code;
}

// 作品名がすでに同じ品番を含むか。全角、ハイフンの有無、数字部のゼロ埋めの違いは同じとみなす
export function titleHasCode(title: string, code: string): boolean {
  // 末尾の英字は小文字のことがある（FJIN-093b）
  const parts = code.toUpperCase().split('-');
  const body = parts.map(p => (/^[0-9]+$/.test(p) ? `0*${Number(p)}` : p)).join('[-‐－ ]?');
  // 300MIUM のように数字で始まる品番は、前に数字が続くものを別の番号とみなす
  const before = /^[0-9]/.test(code) ? '[0-9A-Z]' : '[A-Z]';
  const after = /^[0-9]+$/.test(parts[parts.length - 1]) ? '[0-9]' : '[0-9A-Z]';
  return new RegExp(`(?<!${before})${body}(?!${after})`).test(title.normalize('NFKC').toUpperCase());
}

export function titleWithCode(title: string, code: string | null): string {
  return code && !titleHasCode(title, code) ? `${code} ${title}` : title;
}
