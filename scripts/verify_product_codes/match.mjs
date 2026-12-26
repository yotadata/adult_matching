// /data の DVD 一覧と作品（JSON 1 行 = {external_id, title}、標準入力）を突き合わせ、品番を確認できた件数を規則ごとに出す
import { createInterface } from 'node:readline';
import { loadDvdIndex } from './dvd_index.mjs';
import { normalizeTitle, ruleKey, toCode } from './rules.mjs';

const dvd = loadDvdIndex('/data');

const stats = new Map();
for await (const line of createInterface({ input: process.stdin })) {
  if (!line.startsWith('{')) continue;
  const { external_id, title } = JSON.parse(line);
  const rule = ruleKey('FANZA', external_id) ?? 'FANZA/unparsed';
  const s = stats.get(rule) ?? { works: 0, title: 0, confirmed: 0 };
  s.works++;
  const codes = dvd.get(normalizeTitle(title));
  if (codes) s.title++;
  if (codes?.has(toCode(external_id))) s.confirmed++;
  stats.set(rule, s);
}
console.log('rule,works,title_found,confirmed');
for (const [rule, s] of [...stats].sort()) console.log([rule, s.works, s.title, s.confirmed].join(','));
