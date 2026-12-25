export type VideoEntry = {
  id: string
  title: string | null
  external_id: string | null
  thumbnail_url: string | null
  thumbnail_vertical_url: string | null
  sample_video_url: string | null
  embed_url: string | null
  product_url: string | null
  product_released_at: string | null
  image_urls: string[] | null
  video_source: string | null
  performers: unknown
  tags: unknown
  score: number | null
  model_version: string | null
  source: 'exploitation' | 'exploitation_tag' | 'popularity' | 'exploration'
}

// FANZAのembedURLを生成する
function toEmbedUrl(externalId: string | null): string | null {
  if (!externalId) return null
  return `https://www.dmm.co.jp/litevideo/-/part==/cid=${externalId}/`
}

// RPC の行を応答の形にする。枠ごとに書き写すと列名の取り違えが起きるので、変換はここだけで行う。
// RPC の source は作品の提供元、応答の source は推薦の枠。
export function toVideoEntry(
  item: Record<string, unknown>,
  slot: VideoEntry['source'],
): VideoEntry {
  const externalId = (item.external_id ?? null) as string | null
  return {
    id: String(item.id),
    title: (item.title ?? null) as string | null,
    external_id: externalId,
    thumbnail_url: (item.thumbnail_url ?? null) as string | null,
    thumbnail_vertical_url: (item.thumbnail_vertical_url ?? null) as string | null,
    sample_video_url: (item.sample_video_url ?? null) as string | null,
    embed_url: toEmbedUrl(externalId),
    product_url: (item.product_url ?? null) as string | null,
    product_released_at: (item.product_released_at ?? null) as string | null,
    image_urls: Array.isArray(item.image_urls) ? item.image_urls as string[] : null,
    video_source: (item.source ?? null) as string | null,
    performers: item.performers ?? [],
    tags: item.tags ?? [],
    score: item.score == null ? null : Number(item.score),
    model_version: typeof item.model_version === 'string' ? item.model_version : null,
    source: slot,
  }
}

type SourceRow = { id: string; source: string | null }

// RPC が source を返さなかった場合の保険。videos テーブルから補い、警告を残す。
export async function fillMissingSource(
  entries: VideoEntry[],
  fetchRows: (ids: string[]) => Promise<SourceRow[]>,
): Promise<void> {
  const missing = entries.filter((v) => !v.video_source)
  if (missing.length === 0) return
  console.warn('video_source missing:', missing.map((v) => `${v.source}:${v.id}`).join(','))
  const rows = await fetchRows(missing.map((v) => v.id))
  const sources = new Map(rows.map((row) => [String(row.id), row.source]))
  for (const entry of missing) entry.video_source = sources.get(entry.id) ?? null
}
