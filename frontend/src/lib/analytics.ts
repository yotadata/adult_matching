export type GAEventParams = Record<string, string | number | boolean | undefined>;

declare global {
  interface Window {
    gtag?: (...args: unknown[]) => void;
  }
}

// GA4 はこれらの名前のイベントパラメータを流入元の指定として扱う。
// そのまま送ると参照元が画面名などに書き換わるため、app_ を付けて送る
const TRAFFIC_PARAMS = new Set(['source', 'medium', 'campaign', 'term', 'content']);

const sanitizeParams = (params?: GAEventParams) => {
  if (!params) return undefined;
  const entries = Object.entries(params).filter(([, value]) => value !== undefined && value !== null);
  if (!entries.length) return undefined;
  return Object.fromEntries(entries.map(([key, value]) => [TRAFFIC_PARAMS.has(key) ? `app_${key}` : key, value]));
};

export const trackEvent = (name: string, params?: GAEventParams) => {
  if (typeof window === 'undefined') return;
  if (typeof window.gtag !== 'function') return;
  if (!name) return;
  const payload = sanitizeParams(params) ?? {};
  window.gtag('event', name, payload);
};

export const setGTagUserId = (userId?: string | null) => {
  if (typeof window === 'undefined') return;
  if (typeof window.gtag !== 'function') return;
  window.gtag('set', { user_id: userId ?? null });
};

export const generateSessionId = () => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  const rand = Math.random().toString(16).slice(2, 10);
  return `sess_${Date.now()}_${rand}`;
};

export {};
