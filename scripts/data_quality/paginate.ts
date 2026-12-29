// 取得元の一覧を最後まで読む。途中で欠けた場合は complete=false にして、成功として扱わせない。
type Page = { items: any[]; total_count: number | string };

export async function paginate(options: {
  fetchPage: (offset: number) => Promise<Page>;
  handlePage: (items: any[]) => Promise<void>;
  idOf: (item: any) => string | undefined;
  pageSize?: number;
  maxOffset?: number;
}) {
  const { fetchPage, handlePage, idOf, pageSize = 100, maxOffset = 50000 } = options;
  const seen = new Set<string>();
  let total = 0;
  let fetched = 0;
  for (let offset = 1; offset <= maxOffset; offset += pageSize) {
    const page = await fetchPage(offset);
    // 取得中に作品が増えることがあるので、件数は大きい方を採る
    total = Math.max(total, Number(page.total_count));
    if (!page.items.length) break;
    for (const item of page.items) {
      const id = idOf(item);
      if (id) seen.add(id);
    }
    fetched += page.items.length;
    await handlePage(page.items);
    if (fetched >= total) break;
  }
  // 途中で作品が追加されると、ページの境目で同じ作品が 2 回出て別の作品が漏れる。重複を除いた数で判定する。
  return { total, fetched, unique: seen.size, complete: seen.size >= total };
}
