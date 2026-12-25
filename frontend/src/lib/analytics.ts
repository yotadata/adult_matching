import { classifyStoreLink, pageTypeFromPath } from './affiliateLinks';

export type GAItem = { item_id: string; item_name?: string; item_category?: string };
export type GAEventParams = Record<string, string | number | boolean | GAItem[] | undefined>;

declare global {
  interface Window {
    gtag?: (...args: unknown[]) => void;
    dataLayer?: unknown[];
  }
}

// GA4 はこれらの名前のイベントパラメータを流入元の指定として扱う。
// そのまま送ると参照元が画面名などに書き換わるため、app_ を付けて送る
const TRAFFIC_PARAMS = new Set(['source', 'medium', 'campaign', 'term', 'content']);

// 閲覧した作品や嗜好が分かる値は送らない（User-ID と結び付くため）
const SENSITIVE_PARAMS = new Set(['video_id', 'external_id', 'type', 'gender']);

// URL のうち、利用者名・リスト名・検索語が入る部分
const SENSITIVE_QUERY = ['q', 'list_title', 'add_to_list', 'return_url'];

const MAX_PENDING = 100;

// 認証状態が分かるまでは GA4 の設定もイベント送信もしない
let userIdState: string | null | undefined;
let pending: Array<[string, GAEventParams | undefined]> = [];

const gtag = (...args: unknown[]) => {
  try {
    window.gtag?.(...args);
  } catch {
    // 計測の失敗は画面の操作に影響させない
  }
};

// gtag.js の読み込み前でも命令を積めるようにする（gtag.js は arguments オブジェクトを解釈する）
const ensureGtag = () => {
  window.dataLayer = window.dataLayer ?? [];
  window.gtag =
    window.gtag ??
    function () {
      // eslint-disable-next-line prefer-rest-params
      window.dataLayer!.push(arguments);
    };
};

export const sanitizeUrl = (href: string) => {
  const url = new URL(href, window.location.origin);
  if (url.pathname.startsWith('/u/')) url.pathname = '/u/_';
  SENSITIVE_QUERY.forEach((key) => url.searchParams.delete(key));
  return url.toString();
};

// タイトルは作品名・出演者名・表示名を含むので、画面の種類に置き換える
const pageFields = (href: string) => {
  const pageType = pageTypeFromPath(new URL(href, window.location.origin).pathname);
  return { page_type: pageType, page_title: `性癖ラボ | ${pageType}`, page_location: sanitizeUrl(href) };
};

// 自動送信の page_view にも独自パラメータを付けるには、set ではなく config の更新が必要
const updateConfig = (params: Record<string, string>) => {
  const measurementId = process.env.NEXT_PUBLIC_GA_MEASUREMENT_ID;
  if (measurementId) gtag('config', measurementId, { update: true, ...params });
};

const setPage = (href: string) => {
  const fields = pageFields(href);
  gtag('set', { page_title: fields.page_title, page_location: fields.page_location });
  updateConfig(fields);
};

// gtag.js が画面遷移を検知する前に setPage が積まれるよう、最初の config の前に一度だけ挟む
const watchNavigation = () => {
  (['pushState', 'replaceState'] as const).forEach((method) => {
    const original = window.history[method];
    window.history[method] = function (this: History, data: unknown, unused: string, url?: string | URL | null) {
      try {
        if (url) setPage(new URL(url, window.location.href).toString());
      } catch {
        // 画面遷移は妨げない
      }
      return original.call(this, data, unused, url);
    };
  });
  window.addEventListener('popstate', () => setPage(window.location.href));
};

const send = (name: string, params?: GAEventParams) => {
  const entries = Object.entries(params ?? {})
    .filter(([key, value]) => value !== undefined && value !== null && !SENSITIVE_PARAMS.has(key))
    .map(([key, value]) => [TRAFFIC_PARAMS.has(key) ? `app_${key}` : key, value]);
  gtag('event', name, {
    login_status: userIdState ? 'logged_in' : 'anonymous',
    ...Object.fromEntries(entries),
  });
};

export const trackEvent = (name: string, params?: GAEventParams) => {
  if (typeof window === 'undefined' || !name) return;
  // 送信が後になっても、発生した画面の種類を記録する
  const withPage = { page_type: pageTypeFromPath(window.location.pathname), ...params };
  if (userIdState === undefined) {
    if (pending.length < MAX_PENDING) pending.push([name, withPage]);
    return;
  }
  send(name, withPage);
};

/** 認証状態が分かった時点と、変わるたびに呼ぶ。初回に GA4 を設定して page_view を送る。 */
export const setAnalyticsAuth = (userId: string | null) => {
  if (typeof window === 'undefined' || userId === userIdState) return;
  const first = userIdState === undefined;
  userIdState = userId;
  ensureGtag();
  const loginStatus = userId ? 'logged_in' : 'anonymous';
  if (first) {
    watchNavigation();
    const fields = pageFields(window.location.href);
    // 未ログインで開始した場合は user_id を設定しない
    if (userId) gtag('set', { user_id: userId });
    gtag('set', { page_title: fields.page_title, page_location: fields.page_location });
    gtag('js', new Date());
    const measurementId = process.env.NEXT_PUBLIC_GA_MEASUREMENT_ID;
    if (measurementId) gtag('config', measurementId, { ...fields, login_status: loginStatus });
  } else {
    gtag('set', { user_id: userId });
    // 前のアカウントの属性を残さない
    gtag('set', 'user_properties', { is_operator: null });
    updateConfig({ login_status: loginStatus });
    return;
  }
  const queued = pending;
  pending = [];
  queued.forEach(([name, params]) => send(name, params));
};

/** 運営者（user_profiles.is_admin）を分析で除外できるようにする */
export const setAnalyticsOperator = (userId: string, isOperator: boolean) => {
  if (typeof window === 'undefined' || userId !== userIdState || !isOperator) return;
  gtag('set', 'user_properties', { is_operator: 'true' });
};

/** 作品詳細の表示。作品 ID は送らない */
export const trackViewItem = (productUrl: string | null | undefined, surface: 'page' | 'modal') => {
  const provider = productUrl ? classifyStoreLink(productUrl)?.provider : undefined;
  trackEvent('view_item', {
    view_surface: surface,
    items: [{ item_id: 'video', item_name: 'video', item_category: provider ?? 'unknown' }],
  });
};

export const generateSessionId = () => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  const rand = Math.random().toString(16).slice(2, 10);
  return `sess_${Date.now()}_${rand}`;
};
