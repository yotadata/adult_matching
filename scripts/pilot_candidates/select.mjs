// 候補から、掲載の確認が必要な名前とデータの品質が足りないものを除いて 30 メーカー・70 シリーズを選ぶ。
// 使い方: node select.mjs docs/seo/pilot（candidates.csv と name_review.csv を読み、selected.csv を書く）
import { readFileSync, writeFileSync } from 'node:fs';

const dir = process.argv[2];
const parse = (line) => [...line.matchAll(/(?:^|,)(?:"((?:[^"]|"")*)"|([^,]*))/g)].map((m) => (m[1] ?? m[2]).replace(/""/g, '"'));
const read = (name) => {
  const [head, ...lines] = readFileSync(`${dir}/${name}`, 'utf8').trim().split('\n');
  const keys = parse(head);
  return lines.map((line) => Object.fromEntries(parse(line).map((v, i) => [keys[i], v])));
};

const review = new Map(read('name_review.csv').map((r) => [r.name, r.category]));
const out = [];
for (const [kind, limit] of [['maker', 30], ['series', 70]]) {
  const ok = read('candidates.csv').filter((r) => r.kind === kind).filter((r) =>
    !review.has(r.name) && !review.has(r.maker_name)
    && Number(r.listable_pct) >= 80 && Number(r.sample_pct) >= 80);
  // 需要（検索の表示がある）→ たどれる先（出演者が 10 人以上）→ 表示回数 → 直近 1 年の作品数
  const score = (r) => [Number(r.imp) > 0, Number(r.performers) >= 10, Number(r.imp), Number(r.recent)].map(Number);
  ok.sort((a, b) => {
    const [x, y] = [score(a), score(b)];
    const i = x.findIndex((v, k) => v !== y[k]);
    return i < 0 ? 0 : y[i] - x[i];
  });
  if (ok.length < limit) throw new Error(`${kind}: ${ok.length} 件しかない`);
  out.push(...ok.slice(0, limit).map((r, i) => ({ ...r, rank: i + 1 })));
}
const cols = Object.keys(out[0]);
const cell = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v);
writeFileSync(`${dir}/selected.csv`, [cols, ...out.map((r) => cols.map((c) => r[c]))].map((r) => r.map(cell).join(',')).join('\n') + '\n');
const stat = (kind) => {
  const rows = out.filter((r) => r.kind === kind);
  console.log(kind, rows.length, '検索実績あり', rows.filter((r) => Number(r.imp) > 0).length, '出演者10人以上', rows.filter((r) => Number(r.performers) >= 10).length);
};
stat('maker');
stat('series');
