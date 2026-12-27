/** 作品一覧のカードで共通の見た目。比率や題名の体裁はここだけで変える */
export function WorkCardThumb({ className = '', children }: { className?: string; children?: React.ReactNode }) {
  return <div className={`relative w-full aspect-[3/2] overflow-hidden bg-[#21262d] ${className}`}>{children}</div>;
}

/** 枠いっぱいに画像を敷く。ジャケット全体が入る横長の枠を前提にする */
export const WORK_CARD_IMAGE = 'absolute inset-0 w-full h-full object-cover';

export const WORK_CARD_TITLE = 'text-xs text-[#8b949e] line-clamp-2 leading-snug';
