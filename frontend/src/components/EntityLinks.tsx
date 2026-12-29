import Link from 'next/link';

type Entity = { id: string | number; name: string };

/**
 * 出演者・タグ・シリーズ・メーカーのチップ。スワイプや小窓の操作を中断しないよう、新しいタブで開く。
 * クリックの計測は AffiliateTracker が data-nav-placement を拾う。
 */
export default function EntityLinks({
  items,
  kind,
  placement,
  className,
}: {
  items: Entity[];
  kind: 'performers' | 'tags' | 'series' | 'makers';
  placement: string;
  className: string;
}) {
  return items.map((item) => (
    <Link
      key={item.id}
      href={`/${kind}/${item.id}`}
      target="_blank"
      rel="noopener"
      prefetch={false}
      data-nav-placement={placement}
      onPointerDownCapture={(e) => e.stopPropagation()}
      className={`${className} hover:underline`}
    >
      {item.name}
    </Link>
  ));
}
