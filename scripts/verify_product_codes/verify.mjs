// 標本（JSON 1 行 = {source, external_id, title}）を、DMM 公式 API の DVD 通販の商品 ID と照合して CSV を出す。
// 題名は商品 ID に依存せず検索できるので、変換規則とは独立した確認になる。鍵は出力しない
import { readFileSync } from 'node:fs';
import { dvdKeys, normalizeTitle, ruleKey, toCode } from './rules.mjs';

const { FANZA_API_ID: api_id, FANZA_API_AFFILIATE_ID: affiliate_id } = process.env;
const samples = readFileSync(0, 'utf8').split('\n').filter((l) => l.startsWith('{')).map((l) => JSON.parse(l));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function searchDvd(title) {
  const keyword = title.replace(/【[^】]*】/g, '').slice(0, 40).trim();
  const p = new URLSearchParams({ api_id, affiliate_id, site: 'FANZA', service: 'mono', floor: 'dvd', keyword, hits: '20', output: 'json' });
  for (let attempt = 1; ; attempt++) {
    await sleep(1100 * attempt);
    try {
      const body = await (await fetch(`https://api.dmm.com/affiliate/v3/ItemList?${p}`)).json();
      if (Number(body.result?.status) === 200) return body.result.items ?? [];
      throw new Error(`status ${body.result?.status}`);
    } catch (error) {
      if (attempt === 3) return null;
    }
  }
}

console.log('rule,external_id,code,verdict,official_dvd_ids');
for (const { source, external_id, title } of samples) {
  const code = toCode(external_id);
  const items = await searchDvd(title);
  let verdict = 'error';
  let ids = [];
  if (items) {
    const want = normalizeTitle(title);
    ids = items.filter((i) => normalizeTitle(i.title) === want).map((i) => i.content_id);
    verdict = ids.length === 0 ? 'no_dvd' : ids.some((id) => dvdKeys(id).includes(code)) ? 'match' : 'mismatch';
  }
  console.log([ruleKey(source, external_id), external_id, code, verdict, ids.join(' ')].join(','));
}
