// DVD 通販の一覧（商品 ID と題名）を発売日の範囲ごとに取得して /data に保存する。
// 1 条件で取れるのは 5,000 件までなので、超える範囲は半分に分ける。保存済みの範囲は飛ばすので再開できる
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs';

const { FANZA_API_ID: api_id, FANZA_API_AFFILIATE_ID: affiliate_id } = process.env;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DAY = 86400000;
const iso = (t) => new Date(t).toISOString().slice(0, 10);

async function get(from, to, offset) {
  const p = new URLSearchParams({ api_id, affiliate_id, site: 'FANZA', service: 'mono', floor: 'dvd', hits: '100', sort: 'date',
    offset: String(offset), gte_date: `${iso(from)}T00:00:00`, lte_date: `${iso(to)}T23:59:59`, output: 'json' });
  for (let attempt = 1; ; attempt++) {
    await sleep(900 * attempt);
    try {
      const { result } = await (await fetch(`https://api.dmm.com/affiliate/v3/ItemList?${p}`)).json();
      if (Number(result?.status) === 200) return result;
      throw new Error(`status ${result?.status}`);
    } catch (error) {
      if (attempt === 5) throw new Error(`${iso(from)} offset ${offset}: ${error.message}`);
    }
  }
}

async function range(from, to) {
  const file = `/data/${iso(from)}_${iso(to)}.ndjson`;
  if (existsSync(file)) return readFileSync(file, 'utf8').split('\n').filter(Boolean).length;
  const first = await get(from, to, 1);
  const total = Number(first.total_count);
  if (total >= 5000 && to > from) {
    const mid = from + Math.floor((to - from) / DAY / 2) * DAY;
    return (await range(from, mid)) + (await range(mid + DAY, to));
  }
  if (total >= 5000) console.error(`over limit on one day: ${iso(from)}`);
  const rows = [...(first.items ?? [])];
  for (let offset = 101; offset <= Math.min(total, 4901); offset += 100) rows.push(...((await get(from, to, offset)).items ?? []));
  writeFileSync(`${file}.tmp`, rows.map((i) => JSON.stringify([i.content_id, i.title])).join('\n'));
  renameSync(`${file}.tmp`, file);
  return rows.length;
}

let sum = 0;
for (let y = 1999; y <= 2027; y++) {
  for (let m = 0; m < 12; m++) sum += await range(Date.UTC(y, m, 1), Date.UTC(y, m + 1, 1) - DAY);
  console.error(`${y}: ${sum}`);
}
console.log(`done ${sum}`);
