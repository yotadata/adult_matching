// 取り込みの videos への書き込み。取得値が空の列は送らず、既存値を残す。
// PostgREST の upsert は送った列だけを更新する。新規行では、外した列は DB の既定値(なければ NULL)になる。
// 値を意図して消すときは取り込みを使わず、対象の行と列を指定して UPDATE する。

function isEmpty(value: unknown): boolean {
  if (value === null || value === undefined) return true;
  if (typeof value === 'string') return value.trim() === '';
  if (Array.isArray(value)) return value.length === 0;
  return false; // 0 と false は値として扱う
}

// undefined を代入するのではなくキーごと除く。
// supabase-js は配列の upsert でキー一覧を列指定にするため、キーが残ると NULL で上書きする。
export function omitEmptyValues<T extends object>(payload: T): Partial<T> {
  return Object.fromEntries(Object.entries(payload).filter(([, value]) => !isEmpty(value))) as Partial<T>;
}

// title と source は NOT NULL。空なら挿入も更新もエラーになり、既存値は変わらない。
export function upsertVideo(db: any, payload: { external_id: string }) {
  return db
    .from('videos')
    .upsert([omitEmptyValues(payload)], { onConflict: 'external_id' })
    .select('id')
    .single();
}
