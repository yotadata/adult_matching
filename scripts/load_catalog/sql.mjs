// 選定の結果（selected.csv）を catalog_entities に反映する SQL を出す。
// 使い方: node sql.mjs selected.csv [--publish] | psql ... -v ON_ERROR_STOP=1
import { readFileSync } from 'node:fs';

// 引用符のある CSV を読む
function parseCsv(text) {
  const rows = text.trim().split(/\r?\n/).map((line) =>
    [...line.matchAll(/(?:^|,)(?:"((?:[^"]|"")*)"|([^,]*))/g)].map((m) => (m[1] ?? m[2]).replace(/""/g, '"')));
  const [head, ...body] = rows;
  return body.map((r) => Object.fromEntries(head.map((k, i) => [k, r[i] ?? ''])));
}

const [file, flag] = process.argv.slice(2);
const rows = parseCsv(readFileSync(file, 'utf8'));
// 選定の公開対象（selected.csv）以外は入れない
const bad = rows.filter((r) => r.publication !== 'listed');
if (bad.length) throw new Error(`公開対象でない行がある: ${bad.map((r) => r.name).join(', ')}`);
if (!rows.length) throw new Error('公開対象がない');

const q = (v) => `'${String(v).replace(/'/g, "''")}'`;
const status = flag === '--publish' ? 'published' : 'draft';
const values = rows.map((r) => `(${q(r.kind)}, ${q(r.key)}, ${q(r.maker_key)}, ${q(r.name)}, ${q(status)})`).join(',\n');
console.log(`begin;
set local statement_timeout = '5min';
-- 一度 hidden にした対象は、ここでは戻さない
insert into public.catalog_entities as e (kind, key, maker_key, name, status) values
${values}
on conflict (kind, key, maker_key) do update set name = excluded.name,
  status = case when e.status = 'hidden' then 'hidden' when excluded.status = 'published' then 'published' else e.status end,
  updated_at = now();
select public.refresh_catalog();
select kind, status, count(*) from public.catalog_entities group by 1, 2 order by 1, 2;
commit;`);
