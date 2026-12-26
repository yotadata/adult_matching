// FANZA の女優検索 API から読み仮名と顔写真の URL を取得し、performers に入れる。改名した人は名前も更新する。何度実行してもよい。
const env = (name) => {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is not set`);
  return value;
};

const supabaseUrl = env('NEXT_PUBLIC_SUPABASE_URL');
const serviceKey = env('SUPABASE_SERVICE_ROLE_KEY');
const apiId = env('FANZA_API_ID');
const affiliateId = env('FANZA_API_AFFILIATE_ID');
const apiUrl = process.env.FANZA_ACTRESS_API_URL ?? 'https://api.dmm.com/affiliate/v3/ActressSearch';
const HITS = 100;

async function rpc(name, body) {
  const res = await fetch(`${supabaseUrl}/rest/v1/rpc/${name}`, {
    method: 'POST',
    headers: { apikey: serviceKey, Authorization: `Bearer ${serviceKey}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${name} failed (${res.status})`);
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

async function fetchPage(offset) {
  const url = new URL(apiUrl);
  url.search = new URLSearchParams({ api_id: apiId, affiliate_id: affiliateId, hits: String(HITS), offset: String(offset), sort: 'id', output: 'json' });
  for (let attempt = 1; ; attempt++) {
    const res = await fetch(url).catch(() => null);
    if (res?.ok) return (await res.json()).result;
    // URL には認証情報が入るので出力しない
    if (attempt === 3) throw new Error(`ActressSearch failed at offset ${offset} (${res?.status ?? 'network'})`);
    await new Promise((r) => setTimeout(r, attempt * 2000));
  }
}

let fetched = 0;
let updated = 0;
let total = 0;
for (let offset = 1; ; offset += HITS) {
  const result = await fetchPage(offset);
  total = Number(result?.total_count ?? total);
  const actresses = result?.actress ?? [];
  if (actresses.length === 0) break;
  fetched += actresses.length;
  updated += await rpc('set_performer_rubies', {
    items: actresses.map((a) => ({
      id: String(a.id),
      ruby: a.ruby ?? '',
      name: a.name ?? '',
      // 大きい方（125px）。サイトは https なので揃える
      image: (a.imageURL?.large ?? a.imageURL?.small ?? '').replace(/^http:/, 'https:'),
    })),
  });
  if (fetched >= total) break;
  await new Promise((r) => setTimeout(r, 300));
}

await rpc('refresh_listed_performers', {});
console.log(`fetched ${fetched}/${total}, updated ${updated}`);
if (fetched < total) process.exitCode = 1;
