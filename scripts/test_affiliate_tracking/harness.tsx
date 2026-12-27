// next/navigation は e2e.mjs のビルド時にこのファイル内の usePathname へ差し替える
import { createElement as h, useState } from 'react';
import { createRoot } from 'react-dom/client';
import AffiliateTracker from '@/components/AffiliateTracker';
import { setAnalyticsAuth, trackEvent } from '@/lib/analytics';

const FANZA = 'https://al.fanza.co.jp/?lurl=https%3A%2F%2Fvideo.dmm.co.jp%2Fav&af_id=test-990';
const MGS = 'https://www.mgstage.com/product/product_detail/X-1/?aff=TEST';
const DIRECT = 'https://video.dmm.co.jp/av/content/?id=x1';

const link = (id: string, href: string, placement?: string) =>
  h('p', null, h('a', { id, href, target: '_blank', rel: 'noopener', ...(placement ? { 'data-aff-placement': placement } : {}) }, id));

function App() {
  const [extra, setExtra] = useState(false);
  const [tick, setTick] = useState(0);
  return h('div', null,
    h(AffiliateTracker),
    link('fanza', FANZA, 'video_detail_main'),
    link('mgs', MGS, 'video_list_card'),
    link('direct', DIRECT, 'swipe_vr_overlay'),
    h('p', null, h('a', { id: 'internal', href: '/videos/abc', onClick: (e: Event) => e.preventDefault() }, 'internal')),
    h('button', { id: 'open', onClick: () => setExtra(true) }, 'open modal'),
    h('button', { id: 'rerender', onClick: () => setTick(tick + 1) }, `rerender ${tick}`),
    h('button', { id: 'reserved', onClick: () => trackEvent('probe', { source: 'grid', medium: 'm', position: 1 }) }, 'reserved'),
    extra ? link('modal', FANZA + '&m=1', 'video_modal_main') : null,
  );
}

createRoot(document.getElementById('root')!).render(h(App));
// 認証状態が分かるまでイベントは保留されるので、未ログインとして確定させる
setAnalyticsAuth(null);
