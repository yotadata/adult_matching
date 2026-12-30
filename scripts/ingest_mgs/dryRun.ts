// 書き込まない試し実行の集計。件数だけを返し、題名や URL などの中身は出さない。

const FIELDS = [
  'title', 'thumbnail_url', 'product_released_at', 'duration_seconds', 'director', 'series',
  'maker', 'label', 'price', 'image_urls', 'sample_video_url', 'affiliate_url',
] as const;

type Detail = { values: Record<string, unknown>; genres: string[]; performers: string[] };

export function summarizeDryRun(details: (Detail | null)[]) {
  const parsed = details.filter((d): d is Detail => d !== null);
  const count = (has: (d: Detail) => boolean) => parsed.filter(has).length;
  const filled: Record<string, number> = {};
  for (const field of FIELDS) filled[field] = count((d) => d.values[field] != null && d.values[field] !== '');
  filled.genres = count((d) => d.genres.length > 0);
  filled.performers = count((d) => d.performers.length > 0);
  return { checked: details.length, parsed: parsed.length, failed: details.length - parsed.length, filled };
}
