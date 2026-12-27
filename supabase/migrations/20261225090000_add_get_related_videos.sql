-- 作品詳細ページの関連作品（ルールベース）。
-- 1 回の RPC で「同じシリーズ」「同じ出演者」「内容が近い」の 3 区分を返す。
-- 候補は索引で引ける範囲に上限を掛けて集めるため、実行コストはテーブル全体の大きさに比例しない。
-- 仕様: docs/features/related_videos.md
-- 出演者から作品を引く索引。本番には (video_id, performer_id) しかなく、索引全体の走査になっていた。
-- 約 31 万行と小さく、作成中の書き込み停止は短い（取り込みの時間帯は避ける）
create index if not exists video_performers_performer_id_idx
  on public.video_performers (performer_id, video_id);


-- タグごとの作品数。呼び出しのたびに数えると未キャッシュ時に 1 秒前後かかるため、日次で集計しておく
create materialized view if not exists public.related_tag_video_counts as
  select tag_id, count(*) as video_count from public.video_tags group by tag_id;
create unique index if not exists related_tag_video_counts_tag_id_idx on public.related_tag_video_counts (tag_id);
grant select on public.related_tag_video_counts to anon, authenticated, service_role;

-- 毎日 JST 4:15 に更新する（pg_cron がない環境では何もしない）
do $do$
begin
  if exists (select 1 from pg_available_extensions where name = 'pg_cron') then
    create extension if not exists pg_cron with schema extensions;
    if exists (select 1 from cron.job where jobname = 'refresh_related_tag_video_counts') then
      perform cron.unschedule('refresh_related_tag_video_counts');
    end if;
    perform cron.schedule(
      'refresh_related_tag_video_counts',
      '15 19 * * *',
      'refresh materialized view concurrently public.related_tag_video_counts'
    );
  end if;
end
$do$;

create or replace function public.get_related_videos(p_video_id uuid, p_limit integer default 6)
returns jsonb
language sql
stable
security invoker
set search_path = public
as $$
with params as (
  select least(greatest(coalesce(p_limit, 6), 1), 12) as lim
),
base as (
  select v.id, nullif(v.series, '') as series, normalize(v.title, NFKC) as title_key from videos v where v.id = p_video_id
),
-- 画質・配信形態などは内容の近さを表さないので、推薦の根拠にしない
ignored_tags as materialized (
  select t.id from tags t
  where t.name in (
    'ハイビジョン', 'フルハイビジョン(FHD)', 'ハイビジョン(HD)', '4K',
    '独占配信', '配信専用', '配信専用素人', 'FANZA配信限定', '単体作品',
    '4時間以上作品', '4時間以上', '16時間以上作品', '特典画像付き', 'MGS限定特典映像', 'デジモ'
  )
),
vr_tags as materialized (
  select t.id from tags t where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
),
compilation_tags as materialized (
  select t.id from tags t where t.name in ('ベスト・総集編', '女優ベスト・総集編', '総集編・ベスト')
),
base_is_compilation as (
  select exists (
    select 1 from video_tags vt join compilation_tags c on c.id = vt.tag_id where vt.video_id = p_video_id
  ) as yes
),
-- 珍しいタグほど重くする。集計後に増えたタグは、ありふれたタグとして扱う
base_tags as materialized (
  select vt.tag_id, coalesce(c.video_count, 5000) as df,
         ln(250000.0 / greatest(coalesce(c.video_count, 5000), 1)) as weight
  from video_tags vt
  left join related_tag_video_counts c on c.tag_id = vt.tag_id
  where vt.video_id = p_video_id
    and not exists (select 1 from ignored_tags i where i.id = vt.tag_id)
),
tag_stats as (
  select count(*) as n, coalesce(sum(weight), 0) as total from base_tags
),
-- 出演者が多い作品（オムニバス等）は、共通出演者が内容の近さを表さない
base_performers as materialized (
  select vp.performer_id from video_performers vp
  where vp.video_id = p_video_id
    and (select count(*) from video_performers c where c.video_id = p_video_id) <= 5
),
-- 候補はまず索引だけで集め、videos 本体を読む件数を抑える（本体は大きく、未キャッシュ時の読み込みが遅い）
performer_ids as materialized (
  select c.video_id as id
  from base_performers bp
  cross join lateral (
    select vp.video_id from video_performers vp
    where vp.performer_id = bp.performer_id
    order by vp.video_id desc
    limit 40
  ) c
),
tag_pool as materialized (
  select distinct c.video_id as id
  from (select tag_id from base_tags order by df, tag_id limit 3) rare
  cross join lateral (
    select vt.video_id from video_tags vt where vt.tag_id = rare.tag_id
    order by vt.video_id desc
    limit 100
  ) c
),
-- タグの一致が大きい順に絞ってから本体を読む
tag_ids as materialized (
  select tp.id
  from tag_pool tp
  cross join lateral (
    select coalesce(sum(bt.weight), 0) as tag_score
    from video_tags vt join base_tags bt on bt.tag_id = vt.tag_id
    where vt.video_id = tp.id
  ) t
  order by t.tag_score desc, tp.id
  limit 40
),
candidate_ids as materialized (
  (select v.id from base b join videos v on v.series = b.series limit 40)
  union
  select id from performer_ids
  union
  select id from tag_ids
),
eligible as materialized (
  select v.id, v.title, v.thumbnail_url, v.image_urls, v.source, v.product_released_at, v.sample_video_url,
         normalize(v.title, NFKC) as title_key,
         coalesce(nullif(v.series, '') = b.series, false) as same_series
  from candidate_ids c
  join videos v on v.id = c.id
  cross join base b
  where v.id <> b.id
    and normalize(v.title, NFKC) <> b.title_key
    and v.source <> 'FANZA_ANIME'
    and v.thumbnail_url is not null
    and coalesce(v.affiliate_url, v.product_url) is not null
    and not exists (select 1 from video_tags vt join vr_tags x on x.id = vt.tag_id where vt.video_id = v.id)
),
scored as materialized (
  select e.*,
    (select count(*) from video_performers vp join base_performers bp using (performer_id) where vp.video_id = e.id) as shared_performers,
    t.shared_tags, t.tag_score,
    exists (select 1 from video_tags vt join compilation_tags x on x.id = vt.tag_id where vt.video_id = e.id) as is_compilation
  from eligible e
  cross join lateral (
    select count(*) as shared_tags, coalesce(sum(bt.weight), 0) as tag_score
    from base_tags bt
    join video_tags vt on vt.video_id = e.id and vt.tag_id = bt.tag_id
  ) t
),
ranked as materialized (
  select s.*,
    s.shared_performers * 20
      + case when s.same_series then 15 else 0 end
      + s.tag_score
      + case when s.sample_video_url is not null then 1 else 0 end as score
  from scored s
),
-- 同じ題名の重複登録は 1 件にする
unique_titles as materialized (
  select distinct on (r.title_key) r.* from ranked r
  order by r.title_key, r.score desc, r.product_released_at desc nulls last, r.id
),
series_pick as materialized (
  select u.*, row_number() over (order by u.score desc, u.product_released_at desc nulls last, u.id) as pos
  from unique_titles u
  where u.same_series
  order by pos
  limit (select lim from params)
),
performer_pick as materialized (
  select u.*, row_number() over (order by u.score desc, u.product_released_at desc nulls last, u.id) as pos
  from unique_titles u
  where u.shared_performers > 0
    and (not u.is_compilation or (select yes from base_is_compilation))
    and u.id not in (select id from series_pick)
  order by pos
  limit (select lim from params)
),
-- タグの一致が弱い作品は出さない（件数を埋めない）
similar_pick as materialized (
  select u.*, row_number() over (order by u.score desc, u.product_released_at desc nulls last, u.id) as pos
  from unique_titles u cross join tag_stats s
  where s.n >= 2
    and u.shared_tags >= least(3, s.n)
    and u.tag_score >= s.total * 0.4
    and (not u.is_compilation or (select yes from base_is_compilation))
    and u.id not in (select id from series_pick)
    and u.id not in (select id from performer_pick)
  order by pos
  limit (select lim from params)
),
picked as (
  select 'series' as section, p.pos, p.id, p.title, p.thumbnail_url, p.image_urls, p.source, p.product_released_at from series_pick p
  union all
  select 'performer', p.pos, p.id, p.title, p.thumbnail_url, p.image_urls, p.source, p.product_released_at from performer_pick p
  union all
  select 'similar', p.pos, p.id, p.title, p.thumbnail_url, p.image_urls, p.source, p.product_released_at from similar_pick p
)
select coalesce(jsonb_agg(to_jsonb(picked) order by section, pos), '[]'::jsonb) from picked;
$$;

grant execute on function public.get_related_videos(uuid, integer) to anon, authenticated, service_role;
