/** 作品一覧のカードで共通の見た目。比率や題名の体裁はここだけで変える */
const THUMB_MODE = {
  // 3:2 にそろえて切り抜く
  fixed: 'aspect-[3/2]',
  // 画像の比率のまま表示し、サンプル画像の文字を切らない。高さが不ぞろいに積めるレイアウト用。読み込むまでは 3:2。読み込めない画像がつぶれないよう最低の高さを付ける
  natural: '[&>img]:static [&>img]:block [&>img]:h-auto [&>img]:min-h-24 [&>img]:[aspect-ratio:auto_3/2]',
};

export function WorkCardThumb({ mode = 'fixed', className = '', children }: { mode?: keyof typeof THUMB_MODE; className?: string; children?: React.ReactNode }) {
  return <div className={`relative w-full overflow-hidden bg-[#21262d] ${THUMB_MODE[mode]} ${className}`}>{children}</div>;
}

/** 枠いっぱいに画像を敷く。ジャケット全体が入る横長の枠を前提にする */
export const WORK_CARD_IMAGE = 'absolute inset-0 w-full h-full object-cover';

export const WORK_CARD_TITLE = 'text-xs text-[#8b949e] line-clamp-2 leading-snug';
