// 出演者ページの名前の表示と title / description。持っていない項目は省き、推測で補わない。
// 仕様: docs/seo/03_page_architecture.md の「出演者詳細」

// FANZA は改名した女優を「新名義（旧名義）」で返す
const splitParts = (value: string) => value.split(/[（）()、,]+/).map((part) => part.trim()).filter(Boolean);

/** 見出しに使う名前、別名、読み仮名に分ける */
export function performerNames(name: string, ruby?: string | null) {
  const [main = name, ...aliases] = splitParts(name);
  const [reading, ...aliasReadings] = splitParts(ruby ?? '');
  // 別名があるのに読みに区切りが無いものは、複数の読みが連なっていて分けられないので出さない
  const unsplittable = aliases.length > 0 && aliasReadings.length === 0;
  return { main, aliases, reading: reading && !unsplittable ? reading : null };
}

type Input = {
  name: string;
  siteName: string;
  page: number;
  total: number;
  firstReleasedAt?: string | null;
  latestReleasedAt?: string | null;
  genres?: string[];
};

// 少ない件数は検索結果で見劣りするので、title にはこの数から入れる
const MIN_COUNT_IN_TITLE = 10;

const yearMonth = (value: string) => {
  const parts = new Intl.DateTimeFormat('ja-JP', { year: 'numeric', month: 'numeric', timeZone: 'Asia/Tokyo' })
    .formatToParts(new Date(value));
  const get = (type: string) => parts.find((p) => p.type === type)!.value;
  return { year: get('year'), month: get('month') };
};

const range = (first: string, last: string, suffix = '') => (first === last ? `${first}${suffix}` : `${first}〜${last}${suffix}`);

export function performerMeta({ name, siteName, page, total, firstReleasedAt, latestReleasedAt, genres = [] }: Input) {
  const count = total > 0 ? `全${total.toLocaleString('ja-JP')}作品` : null;
  const period = firstReleasedAt && latestReleasedAt ? [yearMonth(firstReleasedAt), yearMonth(latestReleasedAt)] : null;
  const summary = [
    total >= MIN_COUNT_IN_TITLE && count,
    period && range(period[0].year, period[1].year, '年'),
    ...genres.slice(0, 2),
  ].filter(Boolean).join('・');

  const title = `${name} の出演AV動画一覧${page > 1 ? `（${page}ページ目）` : ''}${summary ? `（${summary}）` : ''} | ${siteName}`;
  const description = [
    `${name}の出演アダルト動画一覧。`,
    count && `${count}を掲載。`,
    period && `配信時期は${range(`${period[0].year}年${period[0].month}月`, `${period[1].year}年${period[1].month}月`)}。`,
    genres.length > 0 && `主なジャンルは${genres.slice(0, 3).join('・')}。`,
    `${siteName}で${name}の作品をまとめてチェックできます。`,
  ].filter(Boolean).join('');

  return { title, description };
}
