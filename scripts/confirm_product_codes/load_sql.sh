#!/usr/bin/env bash
# confirm.mjs の出力を反映して、確認できた候補を official にする SQL を出す。
# 使い方: bash scripts/confirm_product_codes/load_sql.sh confirmed.tsv | psql ... -v ON_ERROR_STOP=1
set -euo pipefail
cat <<'SQL'
begin;
create temp table stg (
  video_id uuid primary key, code text not null, source_external_id text not null,
  url text not null, checked_at timestamptz not null
) on commit drop;
copy stg from stdin;
SQL
cat "$1"
cat <<'SQL'
\.
-- 確認したあとで候補の値が変わった行は、そのままにする。official の行の根拠は上書きしない
with updated as (
  update public.video_product_codes c
  set kind = 'official', official_source_url = s.url, official_confirmed_at = s.checked_at
  from stg s
  where c.video_id = s.video_id and c.code = s.code and c.source_external_id = s.source_external_id
    and c.kind = 'candidate'
  returning 1
)
select count(*) as updated from updated;
commit;
SQL
