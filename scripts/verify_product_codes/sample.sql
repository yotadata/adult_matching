-- 規則の形ごとに、ハッシュ順で 40 件を取る（実行のたびに同じ標本になる）
\pset tuples_only on
\pset format unaligned
with v as (
  select source, external_id, title, regexp_match(external_id, '^(h_[0-9]+|[0-9]+)?([a-z]+)([0-9]+)$') m
  from videos where source in ('FANZA', 'FANZA_AMATEUR')
), r as (
  select source, external_id, title,
    case when m[1] like 'h\_%' then 'h_' when m[1] is not null then 'num' else 'none' end pre,
    case when length(m[3]) <> 5 then length(m[3]) || 'd' when m[3] like '00%' then '5d-00' when m[3] like '0%' then '5d-0' else '5d' end form
  from v where m is not null
), n as (
  select *, row_number() over (partition by source, pre, form order by md5(external_id)) rn from r
)
select json_build_object('source', source, 'external_id', external_id, 'title', title) from n where rn <= 40 order by source, pre, form, rn;
