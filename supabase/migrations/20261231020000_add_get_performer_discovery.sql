-- 女優ページの回遊枠（出演ジャンル・共演した女優・ジャンルが近い女優と作品）。
-- 候補は索引で引ける範囲に上限を掛けて集めるため、実行コストはテーブル全体の大きさに比例しない。
-- 仕様: docs/features/performer_discovery.md
create or replace function public.get_performer_discovery(p_performer_id uuid)
returns jsonb
language sql
stable
security invoker
set search_path = public
as $$
with target as (
  select p.id from performers p where p.id = p_performer_id and p.fanza_actress_id is not null
),
own as materialized (
  select o.video_id as id, o.released_at
  from target t join performer_video_order o on o.performer_id = t.id
  order by o.released_at desc, o.video_id desc
  limit 60
),
vr_tags as materialized (
  select t.id from tags t where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
),
compilation_tags as materialized (
  select t.id from tags t where t.name in ('ベスト・総集編', '女優ベスト・総集編', '総集編・ベスト')
),
-- 画質・配信形態などは内容を表さないので、ジャンルとして扱わない
ignored_tags as materialized (
  select t.id from tags t
  where t.name in (
    'ハイビジョン', 'フルハイビジョン(FHD)', 'ハイビジョン(HD)', '4K',
    '独占配信', '配信専用', '配信専用素人', 'FANZA配信限定', '単体作品',
    '4時間以上作品', '4時間以上', '16時間以上作品', '特典画像付き', 'MGS限定特典映像', 'デジモ'
  )
  union select id from vr_tags
  union select id from compilation_tags
),
-- 出演作に多く、かつ珍しいタグほど、その人らしいとみなす
base_tags as materialized (
  select vt.tag_id,
         count(*) as uses,
         ln(250000.0 / greatest(coalesce(max(c.video_count), 5000), 1)) as weight
  from own o
  join video_tags vt on vt.video_id = o.id
  left join related_tag_video_counts c on c.tag_id = vt.tag_id
  where not exists (select 1 from ignored_tags i where i.id = vt.tag_id)
  group by vt.tag_id
  order by count(*) * ln(250000.0 / greatest(coalesce(max(c.video_count), 5000), 1)) desc, vt.tag_id
  limit 8
),
-- 出演者が多い作品（オムニバス等）の共演は数えない
costar_rows as materialized (
  select vp.performer_id, o.id as video_id, o.released_at
  from own o
  join video_performers vp on vp.video_id = o.id and vp.performer_id <> p_performer_id
  join performers p on p.id = vp.performer_id and p.fanza_actress_id is not null
  where (select count(*) from video_performers c where c.video_id = o.id) <= 5
),
costars as materialized (
  select r.performer_id as id, p.name, count(*) as shared, max(r.released_at) as latest,
         (array_agg(r.video_id order by r.released_at desc, r.video_id))[1] as video_id
  from costar_rows r join performers p on p.id = r.performer_id
  group by r.performer_id, p.name
  order by shared desc, latest desc, r.performer_id
  limit 6
),
tag_pool as materialized (
  select distinct c.video_id as id
  from (select tag_id from base_tags order by uses desc, weight desc, tag_id limit 3) top
  cross join lateral (
    select o.video_id from tag_video_order o
    where o.tag_id = top.tag_id
    order by o.released_at desc, o.video_id desc
    limit 150
  ) c
),
tag_ids as materialized (
  select tp.id, t.score
  from tag_pool tp
  cross join lateral (
    select count(*) as matched, coalesce(sum(bt.weight), 0) as score
    from video_tags vt join base_tags bt on bt.tag_id = vt.tag_id
    where vt.video_id = tp.id
  ) t
  where t.matched >= least(2, (select count(*) from base_tags))
    and not exists (select 1 from performer_video_order o where o.performer_id = p_performer_id and o.video_id = tp.id)
  order by t.score desc, tp.id
  limit 60
),
eligible as materialized (
  select v.id, v.title, v.thumbnail_url, v.image_urls, v.source, v.product_released_at, c.score
  from tag_ids c
  join videos v on v.id = c.id
  where v.source <> 'FANZA_ANIME'
    and v.thumbnail_url is not null
    and coalesce(v.affiliate_url, v.product_url) is not null
    and not exists (select 1 from video_tags vt join vr_tags x on x.id = vt.tag_id where vt.video_id = v.id)
    and not exists (select 1 from video_tags vt join compilation_tags x on x.id = vt.tag_id where vt.video_id = v.id)
),
leads as materialized (
  select e.*, vp.performer_id, p.name
  from eligible e
  join video_performers vp on vp.video_id = e.id and vp.performer_id <> p_performer_id
  join performers p on p.id = vp.performer_id and p.fanza_actress_id is not null
  where (select count(*) from video_performers c where c.video_id = e.id) <= 3
),
similar_performers as materialized (
  select l.performer_id as id, l.name, max(l.score) as score, count(*) as hits,
         (array_agg(l.id order by l.score desc, l.product_released_at desc nulls last, l.id))[1] as video_id
  from leads l
  where not exists (select 1 from costar_rows r where r.performer_id = l.performer_id)
  group by l.performer_id, l.name
  order by score desc, hits desc, l.performer_id
  limit 6
),
-- 同じ人の作品が並ばないよう、出演者ごとに 1 件
similar_videos as materialized (
  select * from (
    select distinct on (coalesce(l.performer_id, e.id)) e.*
    from eligible e
    left join leads l on l.id = e.id
    order by coalesce(l.performer_id, e.id), e.score desc, e.product_released_at desc nulls last, e.id
  ) d
)
select jsonb_build_object(
  'first_released_at', (
    select o.released_at from target t join performer_video_order o on o.performer_id = t.id
    where o.released_at > '-infinity' order by o.released_at, o.video_id limit 1
  ),
  'latest_released_at', (select released_at from own where released_at > '-infinity' order by released_at desc limit 1),
  'genres', coalesce((
    select jsonb_agg(jsonb_build_object('id', t.id, 'name', t.name) order by bt.uses desc, bt.weight desc, t.id)
    from base_tags bt join tags t on t.id = bt.tag_id
  ), '[]'::jsonb),
  'costars', coalesce((
    select jsonb_agg(jsonb_build_object(
      'id', c.id, 'name', c.name,
      'thumbnail_url', v.thumbnail_url, 'image_urls', v.image_urls, 'source', v.source
    ) order by c.shared desc, c.latest desc, c.id)
    from costars c join videos v on v.id = c.video_id
  ), '[]'::jsonb),
  'similar_performers', coalesce((
    select jsonb_agg(jsonb_build_object(
      'id', s.id, 'name', s.name,
      'thumbnail_url', v.thumbnail_url, 'image_urls', v.image_urls, 'source', v.source
    ) order by s.score desc, s.hits desc, s.id)
    from similar_performers s join videos v on v.id = s.video_id
  ), '[]'::jsonb),
  'videos', coalesce((
    select jsonb_agg(jsonb_build_object(
      'id', d.id, 'title', d.title,
      'thumbnail_url', d.thumbnail_url, 'image_urls', d.image_urls, 'source', d.source
    ) order by d.score desc, d.product_released_at desc nulls last, d.id)
    from (
      select * from similar_videos order by score desc, product_released_at desc nulls last, id limit 8
    ) d
  ), '[]'::jsonb)
);
$$;

grant execute on function public.get_performer_discovery(uuid) to anon, authenticated, service_role;
