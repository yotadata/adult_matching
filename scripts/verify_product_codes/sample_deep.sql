-- 有力な 3 規則の追加の標本。英字部が偏らないように、英字部ごとに 1 件ずつ順に取る
-- 件数は、DVD がある割合（1 回目の実測で 50〜68%）から、一致が各 300 件ほどになる数
\pset tuples_only on
\pset format unaligned
with v as (
  select source, external_id, title, regexp_match(external_id, '^(h_[0-9]+|[0-9]+)?([a-z]+)([0-9]+)$') m
  from videos where source = 'FANZA'
), r as (
  select source, external_id, title, m[2] letters,
    case when m[1] like 'h\_%' then 'h_' when m[1] is not null then 'num' else 'none' end pre
  from v where m is not null and length(m[3]) = 5 and m[3] like '00%'
), l as (
  select *, row_number() over (partition by pre, letters order by md5(external_id)) nth from r
), n as (
  select *, row_number() over (partition by pre order by nth, md5(external_id)) rn from l
)
select json_build_object('source', source, 'external_id', external_id, 'title', title)
from n where rn <= case pre when 'none' then 460 when 'h_' then 620 else 540 end order by pre, rn;
