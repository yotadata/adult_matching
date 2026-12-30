// 取得した作品から「取り込んだら何が増えるか」を数える。DB にもネットワークにも触れない。
import type { PreparedVideo, RawActress } from '../data_quality/catalog-write.ts';

export type Existing = { videoIds: Set<string>; fanzaActressIds: Set<string>; tagNames: Set<string> };

// 出演者がこれより多い作品は総集編として数える
export const COMPILATION_CAST = 10;

const actressId = (a: RawActress) => (typeof a === 'string' ? '' : String(a.id ?? '').trim());
const castIds = (v: PreparedVideo) => [...new Set(v.performers.map(actressId).filter(Boolean))];
const hasSample = (v: PreparedVideo) => Boolean(v.values.sample_video_url);

// このサイトは VR を出さないので、取り込みの対象からも外す
export const isVr = (v: PreparedVideo) =>
  String(v.values.title).includes('【VR】') || v.genres.some((g) => g.startsWith('VR') || g.endsWith('VR'));

function count(targets: string[], insert: PreparedVideo[], existing: Existing) {
  const covered = new Set(insert.flatMap(castIds));
  const coveredWithSample = new Set(insert.filter(hasSample).flatMap(castIds));
  return {
    toInsert: insert.length,
    withSample: insert.filter(hasSample).length,
    withoutSample: insert.filter((v) => !hasSample(v)).length,
    targetsRestored: targets.filter((t) => covered.has(t)).length,
    targetsRestoredWithSample: targets.filter((t) => coveredWithSample.has(t)).length,
    videoPerformerLinks: insert.reduce((n, v) => n + castIds(v).length, 0),
    videoTagLinks: insert.reduce((n, v) => n + new Set(v.genres).size, 0),
    newPerformers: new Set(insert.flatMap(castIds).filter((id) => !existing.fanzaActressIds.has(id))).size,
    newTags: [...new Set(insert.flatMap((v) => v.genres))].filter((g) => !existing.tagNames.has(g)),
  };
}

export function buildPlan(targets: string[], videos: PreparedVideo[], existing: Existing) {
  const unique = [...new Map(videos.map((v) => [v.values.external_id, v])).values()];
  const missing = unique.filter((v) => !existing.videoIds.has(v.values.external_id));
  const insert = missing.filter((v) => !isVr(v));

  const byYear: Record<string, { total: number; sample: number }> = {};
  for (const v of insert) {
    const year = String(v.values.product_released_at ?? '不明').slice(0, 4);
    byYear[year] ??= { total: 0, sample: 0 };
    byYear[year].total++;
    if (hasSample(v)) byYear[year].sample++;
  }

  return {
    insert,
    summary: {
      targets: targets.length,
      apiVideos: unique.length,
      alreadyInDb: unique.length - missing.length,
      excludedVr: missing.length - insert.length,
      all: count(targets, insert, existing),
      withoutCompilations: count(targets, insert.filter((v) => castIds(v).length <= COMPILATION_CAST), existing),
      byYear,
    },
  };
}
