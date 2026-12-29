import type { CatalogListItem } from '@/lib/catalog';

// シリーズ一覧のまとめ方。サーバー（ページ分け）とブラウザ（絞り込み）で同じものを使う

/** 1 ページに載せるシリーズ数の目安。メーカーのまとまりは分けないので、超えることがある */
export const SERIES_PER_PAGE = 200;

export type MakerGroup = { key: string; name: string; makerId: string | null; popularity: number; total: number; items: CatalogListItem[] };

// メーカーごとにまとめる。並びは、シリーズの人気の合計、次に作品数の合計が多い順
export function groupByMaker(items: CatalogListItem[]): MakerGroup[] {
  const groups = new Map<string, MakerGroup>();
  for (const item of items) {
    let group = groups.get(item.makerKey);
    if (!group) {
      group = { key: item.makerKey, name: item.makerName ?? 'その他', makerId: item.makerId, popularity: 0, total: 0, items: [] };
      groups.set(item.makerKey, group);
    }
    group.popularity += item.popularity;
    group.total += item.total;
    group.items.push(item);
  }
  return [...groups.values()].sort((a, b) => b.popularity - a.popularity || b.total - a.total || a.key.localeCompare(b.key));
}

/** メーカーの順を保ったまま、シリーズ数でページに区切る */
export function paginateGroups(groups: MakerGroup[], perPage = SERIES_PER_PAGE): MakerGroup[][] {
  const pages: MakerGroup[][] = [];
  let count = perPage;
  for (const group of groups) {
    if (count >= perPage) {
      pages.push([]);
      count = 0;
    }
    pages[pages.length - 1].push(group);
    count += group.items.length;
  }
  return pages;
}
