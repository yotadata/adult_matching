// FANZA API の 1 作品を、書き込み用の形に変換する。取得状態ごとに入れ先を分ける。
//   values    … 取得元が返した値。既存値を上書きする。
//   fallbacks … 代替の欄や推測で作った値。既存値が無い列にだけ入れる。
//   null      … 取得できなかった。列を送らないので既存値が残る。
import type { PreparedVideo, RawActress } from './catalog-write.ts';

function toFanzaAffiliate(rawUrl: string | null | undefined, affiliateId: string | undefined | null): string | null {
  if (!rawUrl) return null;
  if (rawUrl.startsWith('https://al.fanza.co.jp/')) return rawUrl;
  if (!affiliateId) return rawUrl;
  const lurl = encodeURIComponent(rawUrl);
  const aid = encodeURIComponent(affiliateId);
  return `https://al.fanza.co.jp/?lurl=${lurl}&af_id=${aid}&ch=link_tool&ch_id=link`;
}

function coalesce<T>(...vals: (T | undefined | null)[]): T | null {
  for (const v of vals) if (v != null) return v as T;
  return null;
}

function parseDurationSeconds(raw: string | number | null | undefined): number | null {
  if (raw == null) return null;
  // HH:MM:SS または MM:SS 形式 (videoc)
  if (typeof raw === 'string' && raw.includes(':')) {
    const parts = raw.split(':').map(Number);
    if (parts.some(isNaN)) return null;
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    return null;
  }
  // 数値（分）形式 (videoa)
  if (typeof raw === 'number') return raw > 0 ? raw * 60 : null;
  // 文字列の数値（分）
  const asNum = Number(raw);
  if (!isNaN(asNum) && asNum > 0) return asNum * 60;
  // "X分" 形式
  const minMatch = String(raw).match(/(\d+)\s*分/);
  if (minMatch) return parseInt(minMatch[1], 10) * 60;
  return null;
}

function normalizeFanzaDateTime(input: string | undefined | null): string | null {
  if (!input) return null;
  const raw = input.trim();
  if (!raw) return null;
  if (/^\d{8}$/.test(raw)) {
    return `${raw.slice(0, 4)}-${raw.slice(4, 6)}-${raw.slice(6, 8)}T00:00:00`;
  }
  if (/^\d{4}-\d{2}-\d{2}$/.test(raw)) return `${raw}T00:00:00`;
  if (/^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(:\d{2})?$/.test(raw)) {
    const [datePart, timePart] = raw.replace(/\s+/, ' ').split(' ');
    const time = timePart.length === 5 ? `${timePart}:00` : timePart;
    return `${datePart}T${time}`;
  }
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$/.test(raw)) {
    return raw.length === 16 ? `${raw}:00` : raw;
  }
  // 解釈できない形式は「取得できなかった」扱いにする(そのまま送ると行全体の書き込みが失敗する)
  return null;
}

function pickName(value: any): string | null {
  if (!value) return null;
  if (Array.isArray(value)) {
    const names = value.map((v) => (typeof v === 'string' ? v : v?.name)).filter(Boolean);
    return names.length ? names.join(' / ') : null;
  }
  return typeof value === 'string' ? value : value?.name ?? null;
}

export function mapFanzaItem(item: any, source: string, linkAffiliateId?: string | null): PreparedVideo | null {
  // この 2 つが欠けた応答は作品として扱わない。external_id なしで書くと毎回別の行が増える。
  const externalId = String(item?.content_id ?? '').trim();
  const title = String(item?.title ?? '').trim();
  if (!externalId || !title) return null;

  // volume は root level (item.volume) にある。videoa は分数の数値、videoc は HH:MM:SS 形式
  const seconds = parseDurationSeconds(item.volume ?? item.iteminfo?.volume ?? null);
  let price: number | null = null;
  if (item.prices?.price != null) {
    const n = parseFloat(String(item.prices.price).replace(/[^0-9.]/g, ''));
    price = Number.isNaN(n) ? null : n;
  }
  const sm = item.sampleMovieURL ?? {};
  const previewUrl: string | null = coalesce(sm.size_720_480, sm.size_644_414, sm.size_560_360, sm.size_476_306);

  const fallbacks: Record<string, unknown> = {};
  // 第 1 候補の欄があれば値、別の欄で代用したら fallback
  const pick = (column: string, primary: unknown, ...others: unknown[]) => {
    if (primary) return primary as any;
    const other = others.find(Boolean);
    if (other) fallbacks[column] = other;
    return null;
  };
  const { large, list, small } = item.imageURL ?? {};
  const thumbnailUrl = pick('thumbnail_url', large, list, small);
  const verticalUrl = pick('thumbnail_vertical_url', small, large, list);
  // FANZA_AMATEUR は sampleImageURL が返らないことがある。list 画像から推測した URL は fallback にする。
  let generated: string[] | null = null;
  if (source === 'FANZA_AMATEUR' && list) {
    const base = String(list).replace(/jm\.jpg$/, '');
    generated = [1, 2, 3, 4, 5].map((n) => `${base}js-${String(n).padStart(3, '0')}.jpg`);
  }
  const imageUrls = pick('image_urls', item.sampleImageURL?.sample_l?.image, item.sampleImageURL?.sample_s?.image, generated);

  const genres = [item.iteminfo?.genre ?? []].flat().map((g: any) => g?.name).filter(Boolean);
  const actresses: RawActress[] = [item.iteminfo?.actress ?? []].flat().filter(Boolean);

  return {
    values: {
      external_id: externalId,
      title,
      thumbnail_url: thumbnailUrl,
      thumbnail_vertical_url: verticalUrl,
      preview_video_url: previewUrl,
      sample_video_url: previewUrl,
      product_released_at: normalizeFanzaDateTime(item.date),
      // 0 秒は「未設定」の仮の値
      duration_seconds: seconds && seconds > 0 ? seconds : null,
      director: pickName(item.iteminfo?.director),
      series: pickName(item.iteminfo?.series),
      maker: pickName(item.iteminfo?.maker),
      label: pickName(item.iteminfo?.label),
      product_url: item.URL ?? null,
      affiliate_url: item.affiliateURL ?? toFanzaAffiliate(item.URL, linkAffiliateId),
      price,
      image_urls: imageUrls,
      distribution_code: item.jancode ?? null,
      maker_code: item.maker_product ?? item.product_id ?? null,
      source,
    },
    fallbacks,
    genres,
    performers: actresses,
  };
}
