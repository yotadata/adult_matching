-- メーカー・シリーズごとの指標を出す。読み取りだけ。
-- psql の変数: as_of（基準日、日本時間のこの日の終わりまで）、imp（'ID の先頭:表示回数 ...'）
set local timezone = 'Asia/Tokyo';
with p as (
  select (:'as_of'::date + 1)::timestamptz as until, (:'as_of'::date - 364)::timestamptz as recent_from
), imp as materialized (
  select split_part(x, ':', 1) prefix, split_part(x, ':', 2)::bigint n from unnest(string_to_array(:'imp', ' ')) x where x <> ''
), hit as materialized (
  select v.id, sum(i.n)::bigint n from imp i
  join videos v on v.id between (rpad(i.prefix, 32, '0'))::uuid and (rpad(i.prefix, 32, 'f'))::uuid
  group by v.id
), vr as materialized (
  select vt.video_id from video_tags vt join tags t on t.id = vt.tag_id where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
), v as materialized (
  select v.id,
    regexp_replace(lower(normalize(v.maker, nfkc)), '\s', '', 'g') mk, v.maker,
    nullif(regexp_replace(lower(normalize(coalesce(v.series, ''), nfkc)), '\s', '', 'g'), '') sk, v.series,
    coalesce(v.product_released_at >= p.recent_from, false) recent,
    (coalesce(v.thumbnail_url, '') <> '' and coalesce(v.product_url, '') <> '') listable,
    coalesce(v.sample_video_url, '') <> '' sample,
    h.n imp
  from videos v cross join p left join hit h on h.id = v.id
  where coalesce(v.maker, '') <> '' and v.source <> 'FANZA_ANIME'
    and v.created_at < p.until and (v.product_released_at is null or v.product_released_at < p.until)
    and not exists (select 1 from vr where vr.video_id = v.id)
), sm as materialized (
  select sk, count(distinct mk) n from v where sk is not null group by sk
), m as materialized (
  -- 作品と、属するメーカー・シリーズの対応
  select 'maker'::text kind, mk key, ''::text maker_key, maker name, ''::text maker_name, id, recent, listable, sample, imp from v
  union all
  select 'series', sk, mk, series, maker, id, recent, listable, sample, imp from v where sk is not null and sk <> '----'
), g as materialized (
  select kind, key, maker_key, mode() within group (order by name collate "C") name, mode() within group (order by maker_name collate "C") maker_name,
    count(*) works, count(*) filter (where recent) recent_works,
    coalesce(sum(imp), 0) impressions, count(imp) impression_pages,
    count(*) filter (where listable) listable_works, count(*) filter (where sample) sample_works
  from m group by kind, key, maker_key
  having count(*) >= 10
), perf as materialized (
  select m.kind, m.key, m.maker_key, count(distinct vp.performer_id) performers
  from m join g using (kind, key, maker_key) join video_performers vp on vp.video_id = m.id
  group by 1, 2, 3
)
select g.kind, g.key, g.maker_key, g.name, g.maker_name, g.works, g.recent_works, g.impressions, g.impression_pages,
  coalesce(perf.performers, 0) performers, g.listable_works, g.sample_works,
  case when g.kind = 'series' then sm.n else 1 end makers_with_name
from g left join perf using (kind, key, maker_key) left join sm on g.kind = 'series' and sm.sk = g.key
order by g.kind, g.key collate "C", g.maker_key collate "C";
