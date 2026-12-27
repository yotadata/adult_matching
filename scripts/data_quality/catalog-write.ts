// FANZA と MGS の取り込みで共通の書き込み処理。何度実行しても同じ結果になる。
// 関連テーブル(video_tags / video_performers)は追加だけを行い、取得結果に無い紐づけは消さない。
import { upsertVideo } from './video-upsert.ts';
import { syncLinkedFlag } from './ingestion.ts';

export type RawActress = string | { id?: string | number | null; name?: string | null; ruby?: string | null };
export type PreparedVideo = {
  values: { external_id: string; [column: string]: unknown };
  fallbacks?: Record<string, unknown>;
  genres: string[];
  performers: RawActress[];
};

const DEFAULT_TAG_GROUP_NAME = '未分類';

export function createCatalogWriter(db: any, tagGroups: Map<string, string> = new Map(), logName = 'ingest') {
  const tagCache = new Map<string, string>();
  const groupCache = new Map<string, string | null>();
  const performerCache = new Map<string, string>();

  async function tagGroupId(name: string): Promise<string | null> {
    if (groupCache.has(name)) return groupCache.get(name)!;
    const { data, error } = await db.from('tag_groups').select('id').eq('name', name).maybeSingle();
    if (error) throw new Error('Tag group lookup failed');
    groupCache.set(name, data?.id ?? null);
    return data?.id ?? null;
  }

  async function tagId(name: string): Promise<string> {
    if (tagCache.has(name)) return tagCache.get(name)!;
    const { data, error } = await db.from('tags')
      .upsert([{ name }], { onConflict: 'name' })
      .select('id, tag_group_id').single();
    if (error || !data) throw new Error('Tag upsert failed');
    // 未分類のタグにだけ割り当てる。割り当て済み(手動を含む)は変えない。
    if (!data.tag_group_id && tagGroups.size) {
      const groupId = await tagGroupId(tagGroups.get(name) ?? DEFAULT_TAG_GROUP_NAME);
      if (groupId) {
        const { error: groupError } = await db.from('tags')
          .update({ tag_group_id: groupId }).eq('id', data.id).is('tag_group_id', null);
        if (groupError) throw new Error('Tag group update failed');
      }
    }
    tagCache.set(name, data.id);
    return data.id;
  }

  async function findPerformer(column: 'fanza_actress_id' | 'name', value: string): Promise<string | null> {
    const { data, error } = await db.from('performers').select('id').eq(column, value).maybeSingle();
    if (error) throw new Error('Performer lookup failed');
    return data?.id ?? null;
  }

  // null は「この出演者は特定できないので紐づけない」
  async function performerId(actress: RawActress): Promise<string | null> {
    const raw = typeof actress === 'string' ? { name: actress } : actress ?? {};
    const name = raw.name?.trim() || null;
    const fanzaId = String(raw.id ?? '').trim() || null;
    const column = fanzaId ? 'fanza_actress_id' : 'name';
    const key = fanzaId ?? name;
    if (!key) return null;
    const cacheKey = `${column}:${key}`;
    if (performerCache.has(cacheKey)) return performerCache.get(cacheKey)!;

    let id = await findPerformer(column, key);
    if (!id) {
      // 名前が取れない出演者は作らない(ID を名前にした仮の行を残さない)
      if (!name) return null;
      // 並行して同じ出演者が追加されても、先に入った行の名前は変えない
      const { error } = await db.from('performers').upsert(
        [fanzaId ? { name, fanza_actress_id: fanzaId, ...(raw.ruby ? { ruby: raw.ruby } : {}) } : { name }],
        { onConflict: column, ignoreDuplicates: true },
      );
      if (error) throw new Error('Performer upsert failed');
      id = await findPerformer(column, key);
      if (!id) throw new Error('Performer upsert failed');
    }
    performerCache.set(cacheKey, id);
    return id;
  }

  return { tagId, performerId, db, logName };
}

export type CatalogWriter = ReturnType<typeof createCatalogWriter>;

async function link(writer: CatalogWriter, table: string, column: string, videoId: string, ids: string[]): Promise<boolean> {
  if (!ids.length) return true;
  const rows = [...new Set(ids)].map((id) => ({ video_id: videoId, [column]: id }));
  const { error } = await writer.db.from(table).upsert(rows, { onConflict: `video_id,${column}` });
  if (error) console.error(`[${writer.logName}] ${table} upsert failed`);
  return !error;
}

// knownPerformerIds は、呼び出し側で解決済みの出演者(MGS の名前一致)
export async function writeVideo(writer: CatalogWriter, video: PreparedVideo, knownPerformerIds: string[] = []): Promise<boolean> {
  const { data, error } = await upsertVideo(writer.db, video.values, video.fallbacks);
  if (error || !data) {
    console.error(`[${writer.logName}] video upsert failed external_id=${video.values.external_id}:`, error);
    return false;
  }

  const tagIds: string[] = [];
  for (const genre of new Set(video.genres.filter(Boolean))) tagIds.push(await writer.tagId(genre));
  if (!(await link(writer, 'video_tags', 'tag_id', data.id, tagIds))) return false;

  const performerIds = [...knownPerformerIds];
  for (const actress of video.performers) {
    const id = await writer.performerId(actress);
    if (id) performerIds.push(id);
  }
  if (!(await link(writer, 'video_performers', 'performer_id', data.id, performerIds))) return false;

  if (!(await syncLinkedFlag(writer.db, data.id))) {
    console.error(`[${writer.logName}] has_performer sync failed`);
    return false;
  }
  return true;
}

// 順位(source, rank)ごとに上書きしてから、件数より後ろの順位だけを消す。
// どちらかが失敗しても、そのソースのランキングが空になる時間はできない。
export async function replaceRankings(db: any, source: string, rows: { rank: number }[]): Promise<{ error: unknown }> {
  if (!rows.length) return { error: new Error('Empty ranking') };
  const { error } = await db.from('fanza_rankings').upsert(rows, { onConflict: 'source,rank' });
  if (error) return { error };
  return db.from('fanza_rankings').delete().eq('source', source).gt('rank', Math.max(...rows.map((r) => r.rank)));
}
