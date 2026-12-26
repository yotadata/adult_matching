-- 紐付け候補の検証用に、層ごとの標本を取り出す（読み取り専用）。条件は 05_matching.md。
-- 件数と種は変数で指定する: psql -X -v ON_ERROR_STOP=1 -v n=299 -v seed=v1 -f docs/data_quality/match_sample.sql
-- 判定者に渡すときは tier 列を外す。
\if :{?n}
\else
  \set n 20
\endif
\if :{?seed}
\else
  \set seed v1
\endif
BEGIN READ ONLY;
SET LOCAL statement_timeout = '25s';
with r as (
 select id, source, external_id, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds s,
  product_released_at::date rd, nullif(maker,'') maker,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m
 from videos),
n as materialized (select id,source,external_id,t,s,rd,maker, upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') code from r),
p as (select m.id mid, f.id fid, f.source fsrc, m.external_id mx, f.external_id fx,
  case when m.t=f.t then 'A' when abs(m.s-f.s)<=120 and (m.maker=f.maker or abs(m.rd-f.rd)<=14) then 'B' end tier
  from n m join n f on f.code=m.code and f.source<>'mgs' where m.source='mgs'),
ab as (select *, count(*) over (partition by mid) mc, count(*) over (partition by fid) fc from p where tier is not null),
x as (select *, row_number() over (partition by fsrc,tier order by md5(:'seed'||mid::text||fid::text)) rn from ab where mc=1 and fc=1)
select fsrc, tier, rn, mx mgs_external_id, fx fanza_external_id from x where rn <= :n order by fsrc, tier, rn;
COMMIT;
