-- 品番データの不足を測る。結果と説明は 11_product_code_search.md
-- 本番の表は読むだけ。作るのは接続を閉じると消える一時テーブルだけで、集計は読み取り専用にして行う。
\pset footer off
set statement_timeout = '110s';

-- 対象の作品。public = サイトに出る作品（配信終了でなく、VR でない）
create temp table vr as
  select distinct vt.video_id from public.video_tags vt join public.tags t on t.id = vt.tag_id
  where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR');
create unique index on vr (video_id);
analyze vr;
create temp table w as
  select v.id, v.source, v.external_id, v.maker_code, v.distribution_code, v.title, v.maker, v.product_released_at,
         v.delisted_at is null and vr.video_id is null as public
  from public.videos v left join vr on vr.video_id = v.id;
analyze w;
create temp table ids as
  select video_id,
         bool_or(id_type = 'delivery') as delivery,
         bool_or(id_type = 'maker') as maker,
         bool_or(id_type = 'retailer') as retailer
  from public.video_identifiers group by video_id;
create unique index on ids (video_id);
analyze ids;

-- 配信品番（FANZA 系）を、英字部と数字部に分ける。接頭辞、先頭の 0、末尾の英字は捨てる
create temp table dkey as
  select video_id, (m)[1] as letters, (m)[2]::numeric as num
  from (select video_id, regexp_match(lower(value), '^(?:h_[0-9]+|[0-9]+)?([a-z]+)0*([0-9]{1,8})[a-z]{0,3}$') as m
        from public.video_identifiers where id_type = 'delivery' and source = 'fanza_api') s
  where m is not null;
create index on dkey (letters, num);
analyze dkey;
create temp table official as
  select distinct i.video_id, lower((m)[1]) as letters, (m)[2]::numeric as num
  from public.video_identifiers i
  cross join lateral regexp_match(replace(i.value, '-', ''), '^([A-Za-z]+)0*([0-9]{1,8})$') as m
  where i.id_type = 'maker' and i.edition = 'DVD';
analyze official;
set default_transaction_read_only = on;
begin;

\echo '# 1. 情報源ごとの番号がある作品（全件 / サイトに出る作品）'
select w.source, p.scope, count(*) as works,
       count(*) filter (where i.maker) as maker_official,
       count(*) filter (where i.delivery) as delivery,
       count(*) filter (where i.retailer) as retailer,
       count(*) filter (where w.distribution_code <> '') as distribution_code,
       count(*) filter (where w.maker_code = w.external_id or 'mgs_' || w.maker_code = w.external_id) as maker_code_is_id
from w left join ids i on i.video_id = w.id
cross join lateral (values ('all'), (case when w.public then 'public' end)) p(scope)
where p.scope is not null
group by 1, 2 order by 1, 2;

\echo '# 2. 番号の表の内訳'
select id_type, source, edition, count(*) as rows, count(distinct video_id) as works
from public.video_identifiers group by 1, 2, 3 order by 1, 2, 3;

\echo '# 3. MGS の品番欄（maker_code）の形'
select p.scope, count(*) as works,
       count(*) filter (where maker_code ~ '^[0-9]*[A-Z][0-9A-Z]*(-[0-9A-Z]+){1,2}$') as code_shape,
       count(*) filter (where maker_code ~ '^[0-9]*[A-Z][0-9A-Z]*(-[0-9A-Z]+){1,2}$' and 'mgs_' || maker_code = external_id) as shape_and_same_as_id,
       count(*) filter (where maker_code ~ '^[0-9]+[A-Z]+-[0-9]+$') as with_number_prefix,
       count(*) filter (where coalesce(maker_code, '') = '') as empty
from w cross join lateral (values ('all'), (case when public then 'public' end)) p(scope)
where source = 'mgs' and p.scope is not null group by 1 order by 1;

\echo '# 4. 発売年ごと（サイトに出る作品）。FANZA はメーカー品番、MGS は品番の形の maker_code'
select coalesce(extract(year from w.product_released_at)::int::text, '不明') as year,
       count(*) filter (where source = 'FANZA') as fanza,
       count(*) filter (where source = 'FANZA' and i.maker) as fanza_maker,
       count(*) filter (where source = 'FANZA_AMATEUR') as amateur,
       count(*) filter (where source = 'mgs') as mgs,
       count(*) filter (where source = 'mgs' and w.maker_code ~ '^[0-9]*[A-Z][0-9A-Z]*(-[0-9A-Z]+){1,2}$') as mgs_code
from w left join ids i on i.video_id = w.id
where public group by 1 order by 1 desc limit 14;

\echo '# 5. FANZA のメーカーごと（サイトに出る作品、メーカー品番がない数の多い順）'
select coalesce(w.maker, '不明') as maker, count(*) as works,
       count(*) filter (where i.maker) as has_maker,
       count(*) filter (where i.maker is not true) as missing,
       count(*) filter (where i.maker is not true and w.product_released_at >= now() - interval '1 year') as missing_1y
from w left join ids i on i.video_id = w.id
where public and source = 'FANZA' group by 1 order by missing desc limit 30;

\echo '# 6. メーカー数の集中（FANZA、サイトに出る、メーカー品番がない作品）'
with m as (
  select w.maker, count(*) as missing from w left join ids i on i.video_id = w.id
  where public and source = 'FANZA' and i.maker is not true group by 1),
r as (select missing, row_number() over (order by missing desc) as n, sum(missing) over () as total,
             count(*) over () as makers from m)
select makers, total,
       sum(missing) filter (where n <= 10) as top10,
       sum(missing) filter (where n <= 30) as top30,
       sum(missing) filter (where n <= 100) as top100
from r group by makers, total;

\echo '# 7. 題名に品番らしき文字列がある作品（英字2〜6 + ハイフン + 数字3〜5）'
select source, count(*) as works,
       count(*) filter (where title ~ '(^|[^A-Za-z])[A-Z]{2,6}-[0-9]{3,5}([^0-9]|$)') as title_has_code
from w where public group by 1 order by 1;

\echo '# 8. 公式のメーカー品番で、配信品番の部分一致を試す（入力 = 英字+数字、ハイフンと先頭の0を無視）'
\echo '#    hit_self = その作品が当たる、others = 他に当たる作品数'
with r as (
  select o.video_id,
         count(*) filter (where d.video_id = o.video_id) as self,
         count(*) filter (where d.video_id <> o.video_id) as others
  from official o left join dkey d on d.letters = o.letters and d.num = o.num
  group by o.video_id, o.letters, o.num)
select count(*) as official_codes,
       count(*) filter (where self > 0) as hit_self,
       count(*) filter (where self > 0 and others = 0) as only_self,
       count(*) filter (where self > 0 and others between 1 and 4) as self_plus_1_to_4,
       count(*) filter (where self > 0 and others >= 5) as self_plus_5_or_more,
       count(*) filter (where self = 0 and others > 0) as only_others,
       count(*) filter (where self = 0 and others = 0) as no_hit
from r;

\echo '# 9. 同じ形で解釈できる配信品番を持つ作品（FANZA 系、サイトに出る）'
select w.source, count(*) as works, count(d.video_id) as parsable
from w left join dkey d on d.video_id = w.id
where public and w.source <> 'mgs' group by 1 order by 1;

\echo '# 10. MGS の品番を、先頭の数字なしで入力したときに当たる件数（MIUM-001 → 300MIUM-001）'
with m as (
  select regexp_replace(maker_code, '^[0-9]+', '') as short, count(*) as n
  from w where source = 'mgs' and maker_code ~ '^[0-9]*[A-Z][0-9A-Z]*(-[0-9A-Z]+){1,2}$' group by 1)
select count(*) as short_codes, count(*) filter (where n = 1) as unique_short, max(n) as max_hits from m;

\echo '# 11. 配信品番の部分一致で、同じ入力に複数の作品が当たる件数（全 FANZA 系）'
with k as (select letters, num, count(*) as n from dkey group by 1, 2)
select count(*) as keys, count(*) filter (where n = 1) as one_work,
       count(*) filter (where n between 2 and 4) as works_2_to_4,
       count(*) filter (where n >= 5) as works_5_or_more, max(n) as max_works,
       sum(n) filter (where n > 1) as works_sharing_a_key
from k;

rollback;
