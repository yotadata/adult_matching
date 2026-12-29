'use client';

import { useEffect } from 'react';
import { usePathname } from 'next/navigation';
import { trackEvent } from '@/lib/analytics';
import {
  MEASUREMENT_VERSION,
  classifyStoreLink,
  itemTypeFromPath,
  pageTypeFromPath,
  type StoreLink,
} from '@/lib/affiliateLinks';

/**
 * FANZA / MGS への導線の表示とクリックを一括で計測する。
 * - 設置場所は data-aff-placement 属性で指定する
 * - preventDefault しないので、計測に失敗してもリンク遷移は妨げない
 * - 作品 ID やタイトルは送らない
 */
export default function AffiliateTracker() {
  const pathname = usePathname() ?? '/';

  useEffect(() => {
    const pageType = pageTypeFromPath(pathname);
    const seen = new Set<string>();

    const placementOf = (el: Element) =>
      el.closest('[data-aff-placement]')?.getAttribute('data-aff-placement') ?? 'unknown';

    const paramsFor = (el: Element, link: StoreLink) => ({
      affiliate_provider: link.provider,
      page_type: pageType,
      placement_id: placementOf(el),
      click_location: placementOf(el),
      link_id: link.linkId,
      measurement_version: MEASUREMENT_VERSION,
    });

    const recommendationParams = (el: Element) => ({
      placement_id: el.getAttribute('data-rec-placement') ?? 'unknown',
      algorithm: el.getAttribute('data-rec-algorithm') ?? 'unknown',
    });

    const onClick = (event: MouseEvent) => {
      try {
        // auxclick は中クリックのみ対象（右クリックは遷移しない）
        if (event.type === 'auxclick' && event.button !== 1) return;
        const anchor = (event.target as Element | null)?.closest?.('a[href]') as HTMLAnchorElement | null;
        if (!anchor) return;

        const link = classifyStoreLink(anchor.href);
        if (link) {
          // ID なしの直リンクは成果にならないので、クリック率の分子に混ぜない
          trackEvent(link.affiliated ? 'affiliate_click' : 'untracked_store_click', paramsFor(anchor, link));
          return;
        }
        if (anchor.origin === window.location.origin) {
          const itemType = itemTypeFromPath(anchor.pathname);
          if (!itemType) return;
          // 「もっと見る」は推薦枠の中にあるが、作品のクリックではないので導線として数える
          const rec = anchor.hasAttribute('data-nav-placement') ? null : anchor.closest('[data-rec-placement]');
          const navPlacement =
            rec?.getAttribute('data-rec-placement') ??
            anchor.closest('[data-nav-placement]')?.getAttribute('data-nav-placement') ??
            undefined;
          trackEvent('select_item', {
            page_type: pageType,
            item_type: itemType,
            ...(navPlacement && { placement_id: navPlacement }),
          });
          // 推薦枠のクリックは、select_item の内訳として別名でも送る（合算しない）
          if (rec) {
            trackEvent('recommendation_click', {
              page_type: pageType,
              ...recommendationParams(rec),
              position: Number(anchor.getAttribute('data-rec-position')) || undefined,
              destination_type: itemType,
            });
          }
        }
      } catch {
        // 計測の失敗は無視する
      }
    };

    document.addEventListener('click', onClick, true);
    document.addEventListener('auxclick', onClick, true);

    const intersection =
      typeof IntersectionObserver === 'undefined'
        ? null
        : new IntersectionObserver(
            (entries) => {
              for (const entry of entries) {
                if (!entry.isIntersecting) continue;
                const anchor = entry.target as HTMLAnchorElement;
                const link = classifyStoreLink(anchor.href);
                if (!link?.affiliated) continue;
                // 同じページ内で同じ導線は 1 回だけ数える（再描画による重複を防ぐ）
                const key = `${placementOf(anchor)}|${anchor.href}`;
                if (seen.has(key)) continue;
                seen.add(key);
                trackEvent('affiliate_impression', paramsFor(anchor, link));
              }
            },
            { threshold: 0.5 },
          );

    // 推薦枠は縦に長いので、リンクより低いしきい値で表示を数える
    const seenSections = new Set<string>();
    const sectionObserver =
      typeof IntersectionObserver === 'undefined'
        ? null
        : new IntersectionObserver(
            (entries) => {
              for (const entry of entries) {
                if (!entry.isIntersecting) continue;
                const params = recommendationParams(entry.target);
                if (seenSections.has(params.placement_id)) continue;
                seenSections.add(params.placement_id);
                trackEvent('recommendation_view', { page_type: pageType, ...params });
              }
            },
            { threshold: 0.25 },
          );

    const scan = () => {
      // observe は同じ要素に対して何度呼んでも重複しない
      document.querySelectorAll('[data-rec-placement]').forEach((el) => sectionObserver?.observe(el));
      document.querySelectorAll<HTMLAnchorElement>('a[href^="https://"]').forEach((a) => {
        if (classifyStoreLink(a.href)) intersection?.observe(a);
      });
    };

    let mutation: MutationObserver | null = null;
    let waitTimer: ReturnType<typeof setTimeout> | null = null;
    let waited = 0;

    // gtag の準備前に表示イベントを送ると捨てられるため、準備を待ってから監視する
    const start = () => {
      if (typeof window.gtag !== 'function') {
        if (waited++ < 50) waitTimer = setTimeout(start, 200);
        return;
      }
      scan();
      mutation = new MutationObserver(scan);
      mutation.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['href'] });
    };
    start();

    return () => {
      document.removeEventListener('click', onClick, true);
      document.removeEventListener('auxclick', onClick, true);
      intersection?.disconnect();
      sectionObserver?.disconnect();
      mutation?.disconnect();
      if (waitTimer) clearTimeout(waitTimer);
    };
  }, [pathname]);

  return null;
}
