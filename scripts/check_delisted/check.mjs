// FANZA の API に品番を問い合わせ、配信終了を記録する。仕様: docs/features/delisted_videos.md
const API = 'https://api.dmm.com/affiliate/v3/ItemList';
const MIN_SAMPLE = 100;

export async function isListed(externalId, { apiId, affiliateId, fetchImpl = fetch }) {
  const url = new URL(API);
  url.search = new URLSearchParams({ api_id: apiId, affiliate_id: affiliateId, site: 'FANZA', output: 'json', cid: externalId });
  const res = await fetchImpl(url, { signal: AbortSignal.timeout(20000) });
  if (!res.ok) throw new Error(`FANZA API HTTP ${res.status}`);
  const result = (await res.json())?.result;
  const total = Number(result?.total_count ?? NaN);
  if (Number(result?.status) !== 200 || !Number.isSafeInteger(total)) throw new Error('FANZA API: invalid result');
  return total > 0;
}

// 欠けが多すぎる回は API 側の異常とみなし、何も記録しない。そのため全件を問い合わせてから書き込む
export async function run({ targets, check, record, maxMissRatio = 0.2, gapMs = 1000 }) {
  const results = [];
  for (const t of targets) {
    try {
      results.push({ id: t.id, suspect: t.suspect, found: await check(t.external_id) });
    } catch (error) {
      console.error(`中断: ${error.message}`);
      break; // 制限や障害のときは叩き続けない。ここまでの結果は使う
    }
    await new Promise((r) => setTimeout(r, gapMs));
  }
  const missed = results.filter((r) => !r.found).length;
  // 前回欠けた作品の再確認は、欠けて当然なので割合に含めない
  const fresh = results.filter((r) => !r.suspect);
  const freshMissed = fresh.filter((r) => !r.found).length;
  if (fresh.length >= MIN_SAMPLE && freshMissed / fresh.length > maxMissRatio) {
    throw new Error(`見つからない作品が多すぎるため記録しません: ${freshMissed}/${fresh.length}`);
  }
  for (const r of results) await record(r.id, r.found);
  return { checked: results.length, missed, completed: results.length === targets.length };
}

async function main() {
  const env = (name) => {
    const v = process.env[name];
    if (!v) throw new Error(`${name} が未設定です`);
    return v;
  };
  const base = env('SUPABASE_URL');
  const key = env('SUPABASE_SERVICE_ROLE_KEY');
  const rpc = async (name, body) => {
    const res = await fetch(`${base}/rest/v1/rpc/${name}`, {
      method: 'POST',
      headers: { apikey: key, Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(60000),
    });
    if (!res.ok) throw new Error(`${name} HTTP ${res.status}: ${await res.text()}`);
    return res.json();
  };
  const api = { apiId: env('FANZA_API_ID'), affiliateId: env('FANZA_API_AFFILIATE_ID') };
  // DELIST_APPLY=1 のときだけ表示に反映する。それ以外は欠けの回数を数えるだけ
  const apply = process.env.DELIST_APPLY === '1';
  // PostgREST の 1 回の上限が 1,000 行
  const limit = Math.min(Number(process.env.CHECK_LIMIT || 1000), 1000);
  const batches = Number(process.env.CHECK_BATCHES || 5);
  const total = { checked: 0, missed: 0 };
  for (let i = 0; i < batches; i++) {
    const targets = await rpc('get_videos_to_check', { p_limit: limit });
    if (targets.length === 0) break;
    const r = await run({
      targets,
      // 中身を確認したうえで割合の上限を緩めるときに指定する
      maxMissRatio: Number(process.env.MAX_MISS_RATIO || 0.2),
      check: (id) => isListed(id, api),
      record: (id, found) => rpc('record_video_availability', { p_video_id: id, p_found: found, p_apply: apply }),
    });
    total.checked += r.checked;
    total.missed += r.missed;
    console.log(`確認 ${total.checked} 件 / 見つからない ${total.missed} 件（反映: ${apply ? 'する' : 'しない'}）`);
    if (!r.completed) process.exit(1);
  }
}

if (import.meta.url === `file://${process.argv[1]}`) await main();
