// Supabase の REST API で、対象を読み、結果を書く
export function createApi(restUrl, key, fetchFn = fetch) {
  // 時間切れ（57014）は 1 回だけやり直す。1 回目で DB の読み込みが温まる。どの呼び出しも、繰り返しても行は増えない
  async function call(path, body, prefer, retry = true) {
    const res = await fetchFn(`${restUrl}/${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...(key && { apikey: key, authorization: `Bearer ${key}` }), ...(prefer && { prefer }) },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(120000),
    });
    if (!res.ok) {
      const detail = (await res.text()).slice(0, 200);
      if (retry && detail.includes('57014')) return call(path, body, prefer, false);
      throw new Error(`DB の呼び出しに失敗: ${path.split('?')[0]} HTTP ${res.status} ${detail}`);
    }
    const text = await res.text();
    return text ? JSON.parse(text) : null;
  }
  return {
    addDelivery: () => call('rpc/add_delivery_identifiers', {}),
    targets: (limit) => call('rpc/fanza_code_fetch_targets', { p_limit: limit }),
    saveCode: (row) => call('video_identifiers?on_conflict=video_id,id_type,source,edition,value', row, 'resolution=ignore-duplicates'),
    saveCheck: (row) => call('video_identifier_checks?on_conflict=video_id', row, 'resolution=merge-duplicates'),
  };
}
