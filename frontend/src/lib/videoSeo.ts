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
  hasVideo?: boolean;
}): string {
  const released = video.releasedAt
    ? new Date(video.releasedAt).toLocaleDateString('ja-JP', { timeZone: 'Asia/Tokyo' })
    : null;
  const minutes = video.durationSeconds ? Math.round(video.durationSeconds / 60) : 0;
  const facts = [
    video.code && `品番: ${video.code}`,
    // 動画がある作品は、出演者を書き出しの文に入れるので重ねない
    !video.hasVideo && video.performers.length > 0 && `出演: ${performerList(video.performers)}`,
    hasValue(video.maker) && `メーカー: ${video.maker}`,
    released && `発売日: ${released}`,
    minutes > 0 && `収録時間: ${minutes}分`,
  ].filter(Boolean);
  const body = [...facts, video.title].join('。');
  return video.hasVideo ? withVideoLead(body, video.performers) : body.slice(0, 120);
}

function performerList(performers: string[]): string {
  const rest = performers.length - 3;
  return `${performers.slice(0, 3).join('、')}${rest > 0 ? ` ほか${rest}人` : ''}`;
}

// ページで動画を再生できることを、説明文の書き出しで伝える。
// 「サンプル」は有料の印象を与えるので使わない
export function withVideoLead(description: string, performers: string[]): string {
  const lead = performers.length > 0 ? `${performerList(performers)}の出演作を動画でチェック。` : '動画をチェック。';
  return `${lead}${description}`.slice(0, 120);
}

// 検索向けに「動画がある」と言えるプレビュー。配信終了と VR（サイト上で再生できない）は除く
export function searchablePreview<T>(preview: T, delisted: boolean, vr: boolean): T | null {
  return delisted || vr ? null : preview;
}

// 動画の構造化データ。name・thumbnailUrl・uploadDate は Google の必須項目なので、欠けたら出さない。
// duration は本編の長さしか持っていないため、ページの動画の値としては出さない
export function videoObjectJsonLd(video: {
  title: string;
  description: string | null;
  source: string | null;
  thumbnailUrl: string | null;
  releasedAt: string | null;
  preview: { type: 'mp4' | 'iframe'; url: string } | null;
}, now: Date = new Date()) {
  const { preview, thumbnailUrl, releasedAt } = video;
  // 素人作品の画像は、存在せず代わりの画像に転送されるものが多く、実在を確かめられないので出さない
  if (video.source === 'FANZA_AMATEUR') return null;
  // 公開日が未来の作品（予約）は、公開日として出せない
  if (!preview || !thumbnailUrl || !releasedAt || new Date(releasedAt) > now) return null;
  return {
    '@context': 'https://schema.org',
    '@type': 'VideoObject',
    name: video.title,
    description: video.description || video.title,
    thumbnailUrl,
    uploadDate: new Date(releasedAt).toISOString(),
    ...(preview.type === 'mp4' ? { contentUrl: preview.url } : { embedUrl: preview.url }),
  };
}

// パンくずの中間の階層。出演者が 1 人ならその人、そうでなければ公開中のメーカー
export function breadcrumbParent(
  performers: { id: string; name: string }[],
  maker: { name: string; href: string } | undefined,
): { name: string; href: string } | null {
  if (performers.length === 1) return { name: performers[0].name, href: `/performers/${performers[0].id}` };
  return maker ? { name: maker.name, href: maker.href } : null;
}
