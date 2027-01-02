-- FANZA と MGS の両方にある作品で、番号を比べる。結果は 11_product_code_search.md
-- 本番の表は読むだけ。作るのは接続を閉じると消える一時テーブルだけ。
-- 同じ作品の条件: 題名（全角半角をそろえ、記号と空白を除く。10 文字以上）が同じで、再生時間の差が 3 分以内。番号は条件に使わない
\pset footer off
set statement_timeout = '110s';
create temp table t as
  select id, source, duration_seconds as sec, upper(external_id) as ext, maker_code,
         lower(regexp_replace(normalize(title, NFKC), '[[:space:][:punct:]【】「」『』（）・、。～〜♪♡☆★…！？]', '', 'g')) as k
  from public.videos
  where source in ('FANZA', 'mgs') and delisted_at is null and duration_seconds > 0;
create index on t (k) where source = 'FANZA';
analyze t;
create temp table pair as
  select m.id as mgs_id, f.id as fanza_id,
         upper(m.maker_code) as mgs_code,
         regexp_match(upper(m.maker_code), '^([0-9]*)([A-Z]+)-0*([0-9]+)[A-Z]{0,3}$') as mp,
         regexp_match(f.ext, '^(?:H_[0-9]+|[0-9]+)?([A-Z]+)0*([0-9]+)[A-Z]{0,3}$') as fp,
         o.value as official
  from t m
  join t f on f.source = 'FANZA' and f.k = m.k and abs(f.sec - m.sec) <= 180
  left join public.video_identifiers o on o.video_id = f.id and o.id_type = 'maker' and o.edition = 'DVD'
  where m.source = 'mgs' and length(m.k) >= 10;
analyze pair;
set default_transaction_read_only = on;
begin;

-- MGS の 1 作品に FANZA が複数あるときは、どれか 1 つが一致すれば一致とする
-- 形: 300MIUM-001 は「数字が先頭」、ABW-123 は「英字から」、741P032-G04 などはそれ以外
\echo '# 1. MGS の品番と FANZA の配信品番（英字と数字）'
with p as (
  select mgs_id,
         case when mp is null then '3 そのほかの形' when mp[1] <> '' then '1 数字が先頭' else '2 英字から' end as shape,
         bool_or(mp[2] = fp[1] and mp[3]::numeric = fp[2]::numeric) as same
  from pair group by 1, 2)
select shape, count(*) as works, count(*) filter (where same) as same, count(*) filter (where same is not true) as different
from p group by 1 order by 1;

\echo '# 2. FANZA 側に公式のメーカー品番がある組の数'
select count(distinct mgs_id) as works from pair where official is not null;

\echo '# 3. 例（形ごと、一致と不一致を 3 件ずつ）'
select shape, same, mgs_code, fanza_delivery from (
  select case when mp is null then '3 そのほかの形' when mp[1] <> '' then '1 数字が先頭' else '2 英字から' end as shape,
         coalesce(mp[2] = fp[1] and mp[3]::numeric = fp[2]::numeric, false) as same,
         mgs_code, t.ext as fanza_delivery,
         row_number() over (partition by mp is null, mp[1] <> '', coalesce(mp[2] = fp[1] and mp[3]::numeric = fp[2]::numeric, false) order by md5(mgs_id::text)) as n
  from pair join t on t.id = pair.fanza_id) s
where n <= 3 order by shape, same desc, n;

rollback;
