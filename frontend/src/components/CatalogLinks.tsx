'use client';

import { useEffect, useState } from 'react';
import EntityLinks from '@/components/EntityLinks';
import { CATALOG, getCatalogLinks, type CatalogLinkMap } from '@/lib/catalog';

/** 開いている 1 作品のシリーズ・メーカーへのリンク。公開中のページがなければ何も出さない */
export default function CatalogLinks({ videoId, placement, className }: { videoId: string; placement: string; className: string }) {
  const [links, setLinks] = useState<CatalogLinkMap>({});

  useEffect(() => {
    let cancelled = false;
    setLinks({});
    getCatalogLinks(videoId).then((l) => { if (!cancelled) setLinks(l); });
    return () => { cancelled = true; };
  }, [videoId]);

  if (!links.series && !links.maker) return null;
  const items = (kind: 'series' | 'maker') => {
    const link = links[kind];
    return link ? [{ id: link.id, name: `${CATALOG[kind].label}: ${link.name}` }] : [];
  };
  return (
    <div className="flex flex-wrap gap-1.5">
      <EntityLinks items={items('series')} kind="series" placement={placement} className={className} />
      <EntityLinks items={items('maker')} kind="makers" placement={placement} className={className} />
    </div>
  );
}
