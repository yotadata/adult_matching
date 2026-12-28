// 作品詳細の title・description・パンくず。本文にある事実だけを使い、欠けた項目は省く

// これより短い作品名は、それだけでは何の作品か分からないので、出演者かメーカーを足す
const SHORT_TITLE = 15;

// 「----」のような空欄の代わりの値
export const hasValue = (value: string | null | undefined): value is string => !!value && !/^[-ー－\s]+$/.test(value);

export function titleWithContext(title: string, performers: string[], maker: string | null): string {
  if ([...title].length >= SHORT_TITLE) return title;
  // 作品名にすでにある名前は重ねない
  if (performers.length > 0) {
    const added = performers.filter(name => !title.includes(name)).slice(0, 2);
    return added.length > 0 ? `${title}（${added.join('・')}）` : title;
  }
  return hasValue(maker) && !title.includes(maker) ? `${title}（${maker}）` : title;
}

// 長い作品名は検索結果で切れるので、作品ごとに違う事実を先に置く
export function videoDescription(video: {
  title: string;
  code: string | null;
  performers: string[];
  maker: string | null;
  releasedAt: string | null;
  durationSeconds: number | null;
}): string {
  const rest = video.performers.length - 3;
  const released = video.releasedAt
    ? new Date(video.releasedAt).toLocaleDateString('ja-JP', { timeZone: 'Asia/Tokyo' })
    : null;
  const minutes = video.durationSeconds ? Math.round(video.durationSeconds / 60) : 0;
  const facts = [
    video.code && `品番: ${video.code}`,
    video.performers.length > 0 && `出演: ${video.performers.slice(0, 3).join('、')}${rest > 0 ? ` ほか${rest}人` : ''}`,
    hasValue(video.maker) && `メーカー: ${video.maker}`,
    released && `発売日: ${released}`,
    minutes > 0 && `収録時間: ${minutes}分`,
  ].filter(Boolean);
  return [...facts, video.title].join('。').slice(0, 120);
}

// パンくずの中間の階層。出演者が 1 人ならその人、そうでなければ公開中のメーカー
export function breadcrumbParent(
  performers: { id: string; name: string }[],
  maker: { name: string; href: string } | undefined,
): { name: string; href: string } | null {
  if (performers.length === 1) return { name: performers[0].name, href: `/performers/${performers[0].id}` };
  return maker ? { name: maker.name, href: maker.href } : null;
}
