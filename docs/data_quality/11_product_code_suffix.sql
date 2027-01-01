-- 配信品番の末尾の英字が何を表すかを調べる。本番の表は読むだけ。作るのは一時テーブルだけ
\pset footer off
set statement_timeout = '110s';
create temp table a as
  select lower(external_id) as ext, duration_seconds as sec, product_released_at as rel,
         normalize(title, NFKC) as title,
         regexp_match(lower(external_id), '^((?:h_[0-9]+|[0-9]+)?[a-z]+[0-9]+)([a-z]{1,3})$') as p
  from public.videos where source in ('FANZA', 'FANZA_AMATEUR') and delisted_at is null;
create temp table x as select ext, sec, rel, title, p[1] as base, p[2] as suffix from a where p is not null;
create index on a (ext);
analyze a; analyze x;
set default_transaction_read_only = on;
begin;

\echo '# 1. 末尾の英字ごと。base = 末尾を除いた ID の作品、siblings = 同じ base で末尾が違う作品'
with sib as (select base, count(*) as n from x group by 1)
select x.suffix, count(*) as works,
       count(b.ext) as base_exists,
       count(*) filter (where sib.n > 1) as has_sibling,
       round(avg(x.sec) / 60) as avg_min,
       count(*) filter (where x.title ~* 'AI.{0,6}(リマスター|版)|リマスター') as title_remaster,
       count(*) filter (where x.title ~ '特典|限定') as title_bonus,
       count(*) filter (where x.title ~ '前編|後編|[Vv][Oo][Ll]\.? ?[0-9]|第[0-9一二三]+[章部巻話]|パート ?[0-9]') as title_part,
       count(*) filter (where x.title ~* 'BEST|ベスト|総集編') as title_best
from x join sib using (base) left join a b on b.ext = x.base
group by 1 having count(*) >= 20 order by works desc;

\echo '# 2. base の作品がある組の比較（再生時間の差が 3 分以内か、base より短いか長いか）'
select x.suffix, count(*) as pairs,
       count(*) filter (where abs(x.sec - b.sec) <= 180) as same_length,
       count(*) filter (where x.sec < b.sec - 180) as shorter,
       count(*) filter (where x.sec > b.sec + 180) as longer,
       count(*) filter (where x.rel > b.rel + interval '30 days') as released_later
from x join a b on b.ext = x.base group by 1 having count(*) >= 5 order by pairs desc;

\echo '# 3. 例（末尾ごとに 2 件。base があればその再生時間も）'
select suffix, ext, round(sec / 60.0) as min, base_ext, base_min, siblings from (
  select x.suffix, x.ext, x.sec, b.ext as base_ext, round(b.sec / 60.0) as base_min,
         (select string_agg(y.suffix, ',' order by y.suffix) from x y where y.base = x.base) as siblings,
         row_number() over (partition by x.suffix order by md5(x.ext)) as n
  from x left join a b on b.ext = x.base
  where x.suffix in ('a', 'b', 'c', 'ai', 'z', 'r', 'bod', 'tk', 'v', 'so', 'dl')) s
where n <= 2 order by suffix, ext;

\echo '# 4. 題名の【】の見出し（末尾ごとに多いもの）'
select suffix, tag, n, of_works from (
  select x.suffix, m[1] as tag, count(distinct x.ext) as n,
         (select count(*) from x y where y.suffix = x.suffix) as of_works,
         row_number() over (partition by x.suffix order by count(distinct x.ext) desc) as r
  from x cross join lateral regexp_matches(x.title, '【([^】]{1,14})】', 'g') m
  where x.suffix in ('a', 'b', 'c', 'e', 'ex', 'v', 'z', 'h', 'ai', 'd', 'za', 'n', 'r')
  group by 1, 2) s
where r <= 3 and n >= 5 order by suffix, n desc;

rollback;
