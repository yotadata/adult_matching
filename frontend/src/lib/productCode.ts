// 作品詳細に出す品番。仕様: docs/features/product_code.md

// 効果を比べるため、品番を出すのは作品の半分だけ。割り当ては ID で固定し、途中で変えない
export function showsProductCode(videoId: string): boolean {
  return parseInt(videoId[0], 16) % 2 === 0;
}

// 作品名がすでに同じ品番を含むか。全角、ハイフンの有無、ゼロ埋めの違いは同じとみなす
export function titleHasCode(title: string, code: string): boolean {
  const [letters, digits] = code.split('-');
  const pattern = new RegExp(`(?<![A-Z])${letters}[-‐－ ]?0*${Number(digits)}(?![0-9])`);
  return pattern.test(title.normalize('NFKC').toUpperCase());
}

export function titleWithCode(title: string, code: string | null): string {
  return code && !titleHasCode(title, code) ? `${code} ${title}` : title;
}
