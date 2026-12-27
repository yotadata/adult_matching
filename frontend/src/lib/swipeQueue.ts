// スワイプでまだ判定していない作品を端末に残し、次に開いたときに取得を待たず表示する。
import type { CardData } from '@/components/SwipeCard';

const KEY = 'swipe_queue_v1';
// 古い一覧は、配信終了などで出せない作品が混じるので使わない
const MAX_AGE_MS = 24 * 60 * 60 * 1000;

export const GUEST_OWNER = 'guest';
/** 保存を捨てたことを、開いているスワイプ画面に知らせるイベント */
export const SWIPE_QUEUE_CLEARED = 'swipe-queue-cleared';

/** owner は利用者ID。別の利用者やゲストの一覧は返さない。 */
export function loadSwipeQueue(owner: string): CardData[] {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? 'null');
    if (!saved || saved.owner !== owner || Date.now() - saved.savedAt > MAX_AGE_MS) return [];
    return Array.isArray(saved.cards) ? saved.cards : [];
  } catch {
    return [];
  }
}

export function saveSwipeQueue(owner: string, cards: CardData[]) {
  try {
    if (cards.length === 0) localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, JSON.stringify({ owner, savedAt: Date.now(), cards }));
  } catch {
    // 保存できない環境では、毎回取得するだけ
  }
}

/** おすすめの条件を変えたときに呼び、保存した作品を捨てる。 */
export function clearSwipeQueue() {
  try {
    localStorage.removeItem(KEY);
    window.dispatchEvent(new Event(SWIPE_QUEUE_CLEARED));
  } catch {}
}
