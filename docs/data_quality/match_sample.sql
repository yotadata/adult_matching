-- 紐付け候補の集計と、検証用の標本抽出(読み取り専用)。条件は 05_matching.md。
-- 集計と抽出は、このファイルの同じ候補定義を使う。
-- 集計: psql -X -v ON_ERROR_STOP=1 -v mode=summary -f docs/data_quality/match_sample.sql
-- 抽出: psql -X -v ON_ERROR_STOP=1 -v n=299 -v seed=v1 -f docs/data_quality/match_sample.sql
-- 判定者に渡すときは tier 列を外す。
\if :{?n}
\else
  \set n 20
\endif
\if :{?seed}
\else
  \set seed v1
\endif
\if :{?mode}
\else
  \set mode sample
\endif
SELECT :'mode' = 'summary' AS summary \gset
BEGIN READ ONLY;
SET LOCAL statement_timeout = '25s';
SET LOCAL work_mem = '16MB';
\set candidates 'with r as (select id, source, external_id, md5(lower(regexp_replace(title,''[[:space:]　【】\\[\\]（）()]'','''',''g''))) t, duration_seconds s, product_released_at::date rd, nullif(maker,'''') maker, regexp_match(regexp_replace(case when source=''mgs'' then maker_code else external_id end,''^(h_[0-9]+)?[0-9_]*'',''''),''^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$'',''i'') m from videos), n as materialized (select id,source,external_id,t,s,rd,maker, upper(m[1])||''-''||(m[2]::numeric)::text||coalesce(upper(m[3]),'''') code from r where m is not null), p as (select m.id mid, f.id fid, f.source fsrc, m.external_id mx, f.external_id fx, case when m.t=f.t then ''A'' when abs(m.s-f.s)<=120 and (m.maker=f.maker or abs(m.rd-f.rd)<=14) then ''B'' else ''C'' end tier from n m join n f on f.code=m.code and f.source<>''mgs'' where m.source=''mgs''), mside as (select mid, count(*) mc, count(distinct fsrc) msources from p where tier<>''C'' group by 1), fside as (select fid, count(*) fc from p where tier<>''C'' group by 1), x as materialized (select p.*, coalesce(mc,0) mc, coalesce(msources,0) msources, coalesce(fc,0) fc from p left join mside using (mid) left join fside using (fid))'
\if :summary
:candidates
select fsrc, tier, count(*) pairs, count(distinct mid) mgs_works,
  count(*) filter (where tier<>'C' and mc=1 and fc=1) one_to_one,
  count(*) filter (where tier<>'C' and mc>1) mgs_side_multiple,
  count(*) filter (where tier<>'C' and msources>1) across_floors,
  count(*) filter (where tier<>'C' and fc>1) partner_side_multiple,
  count(*) filter (where tier='C' and (mc>0 or fc>0)) c_competes_with_ab
from x group by 1,2 order by 1,2;
\else
:candidates , y as (select *, row_number() over (partition by fsrc,tier order by md5(:'seed'||mid::text||fid::text)) rn from x where tier<>'C' and mc=1 and fc=1)
select fsrc, tier, rn, mx mgs_external_id, fx fanza_external_id from y where rn <= :n order by fsrc, tier, rn;
\endif
COMMIT;
