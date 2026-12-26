// 記録済みの DVD の商品 ID から、API を呼ばずに判定し直す（比較の規則を直したときに使う）
import { readFileSync } from 'node:fs';
import { dvdKeys } from './rules.mjs';

const [header, ...rows] = readFileSync(0, 'utf8').trim().split('\n');
console.log(header);
for (const row of rows) {
  const [rule, id, code, verdict, ids = ''] = row.split(',');
  const next = ids ? (ids.split(' ').some((x) => dvdKeys(x).includes(code)) ? 'match' : 'mismatch') : verdict;
  console.log([rule, id, code, next, ids].join(','));
}
