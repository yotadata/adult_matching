// アフィリエイト計測用の純粋関数。DOM に依存しないので単体テストできる。

export const MEASUREMENT_VERSION = '1';

export type PageType =
  | 'home' | 'grid' | 'swipe' | 'video' | 'performer' | 'performer_tag' | 'tag' | 'maker' | 'series' | 'ranking' | 'search' | 'list' | 'user_list' | 'quiz' | 'other';

export type StoreLink = {
  provider: 'fanza' | 'mgs';
  /** アフィリエイトIDが付いていない直リンクは false（成果にならない） */
  affiliated: boolean;
  linkId: 'al_redirect' | 'mgs_product' | 'direct';
};

const FANZA_REDIRECT_HOSTS = ['al.fanza.co.jp', 'al.dmm.co.jp', 'al.dmm.com'];
const FANZA_STORE_HOSTS = ['video.dmm.co.jp', 'www.dmm.co.jp'];

export function classifyStoreLink(href: string): StoreLink | null {
  let url: URL;
  try {
    url = new URL(href);
  } catch {
    return null;
  }
  const host = url.hostname;

  if (FANZA_REDIRECT_HOSTS.includes(host)) {
    return { provider: 'fanza', affiliated: url.searchParams.has('af_id'), linkId: 'al_redirect' };
  }
  if (FANZA_STORE_HOSTS.includes(host)) {
    return { provider: 'fanza', affiliated: url.searchParams.has('af_id'), linkId: 'direct' };
  }
  if (host === 'www.mgstage.com' || host === 'mgstage.com') {
    const affiliated = url.searchParams.has('aff') || url.searchParams.has('form');
    return { provider: 'mgs', affiliated, linkId: affiliated ? 'mgs_product' : 'direct' };
  }
  return null;
}

export function pageTypeFromPath(pathname: string): PageType {
  if (pathname === '/') return 'home';
  if (pathname === '/grid') return 'grid';
  if (pathname === '/swipe') return 'swipe';
  if (pathname.startsWith('/videos/')) return 'video';
  // 組み合わせページは女優詳細より先に判定する。
  if (/^\/performers\/[^/]+\/tags\/[^/]+\/?$/.test(pathname)) return 'performer_tag';
  if (pathname.startsWith('/performers/')) return 'performer';
  if (pathname === '/tags' || pathname.startsWith('/tags/')) return 'tag';
  if (pathname === '/makers' || pathname.startsWith('/makers/')) return 'maker';
  if (pathname === '/series' || pathname.startsWith('/series/')) return 'series';
  if (pathname === '/explore') return 'search';
  if (pathname.startsWith('/list/')) return 'list';
  if (pathname.startsWith('/u/')) return 'user_list';
  if (pathname === '/quiz' || pathname.startsWith('/quiz/')) return 'quiz';
  return 'other';
}

/** サイト内の作品・出演者・ジャンルのページへのリンクなら種別を返す。ID は返さない（GA4 に送らないため）。 */
export function itemTypeFromPath(pathname: string): 'video' | 'performer' | 'tag' | 'maker' | 'series' | null {
  if (pathname.startsWith('/videos/')) return 'video';
  if (pathname.startsWith('/performers/')) return 'performer';
  if (pathname.startsWith('/tags/')) return 'tag';
  if (pathname.startsWith('/makers/')) return 'maker';
  if (pathname.startsWith('/series/')) return 'series';
  return null;
}
