// 公開リストと公開プロフィールを検索に載せる条件。ページ（noindex）とサイトマップ生成で同じ値を使う。
export const MIN_INDEXABLE_VIDEOS = 3;

/** @param {number} videoCount */
export const isIndexable = (videoCount) => videoCount >= MIN_INDEXABLE_VIDEOS;

/**
 * プロフィールの作品数は、公開中のリストの作品数の合計（同じ作品が複数のリストにあれば重ねて数える）
 * @param {{ video_count?: number | null }[]} lists
 */
export const profileVideoCount = (lists) => lists.reduce((sum, l) => sum + Number(l.video_count ?? 0), 0);
