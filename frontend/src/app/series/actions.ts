'use server';

import { getCatalogList, type CatalogListItem } from '@/lib/catalog';

/** 検索とジャンルの絞り込みで使う全件。ページの HTML には載せず、絞り込むときに読み込む */
export async function loadAllSeries(): Promise<CatalogListItem[]> {
  return getCatalogList('series');
}
