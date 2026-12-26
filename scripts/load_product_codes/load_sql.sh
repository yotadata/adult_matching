#!/usr/bin/env bash
# export.mjs の出力を video_product_codes に反映する SQL を出す。表の中身を、渡したファイルと同じにする。
# 使い方: bash scripts/load_product_codes/load_sql.sh rows.tsv | psql ... -v ON_ERROR_STOP=1
set -euo pipefail
cat <<'SQL'
begin;
create temp table stg (like public.video_product_codes including defaults) on commit drop;
copy stg (video_id, code, source_external_id, rule, rules_version, dvd_content_id) from stdin;
SQL
cat "$1"
cat <<'SQL'
\.
-- DVD 一覧の取得漏れなどで件数が急に減ったら、何も変えずに止める
do $$
declare
  new_rows bigint := (select count(*) from stg);
  old_rows bigint := (select count(*) from public.video_product_codes where kind = 'candidate');
begin
  if new_rows = 0 or new_rows < old_rows * 0.9 then
    raise exception '件数が少なすぎます（現在 % 件、新しい % 件）', old_rows, new_rows;
  end if;
end $$;
-- 公式に確認した行は、照合結果から外れても消さない
delete from public.video_product_codes c where c.kind = 'candidate' and not exists (select 1 from stg s where s.video_id = c.video_id);
insert into public.video_product_codes as c
select s.* from stg s where exists (select 1 from public.videos v where v.id = s.video_id)
on conflict (video_id) do update set
  code = excluded.code, source_external_id = excluded.source_external_id, rule = excluded.rule,
  rules_version = excluded.rules_version, dvd_content_id = excluded.dvd_content_id, verified_at = excluded.verified_at,
  -- 照合した値が変わったら、公式の確認はやり直す
  kind = case when c.code = excluded.code then c.kind else 'candidate' end,
  official_source_url = case when c.code = excluded.code then c.official_source_url end,
  official_confirmed_at = case when c.code = excluded.code then c.official_confirmed_at end
where (c.code, c.source_external_id, c.rule, c.rules_version, c.dvd_content_id)
  is distinct from (excluded.code, excluded.source_external_id, excluded.rule, excluded.rules_version, excluded.dvd_content_id);
select count(*) as rows_after from public.video_product_codes;
commit;
SQL
