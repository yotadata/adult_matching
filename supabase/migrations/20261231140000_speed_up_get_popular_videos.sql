-- get_popular_videos が全作品に点数を付けて並べ替えていて、本番の実行時間の上限を超えていた。
-- 点数が付くのは直近にいいねがある作品と FANZA ランキングの作品だけなので、そこから上位を選ぶ。
-- 点数のない作品は返さない（足りない枠は呼び出し側がランダム取得で埋める）
create or replace function public.get_popular_videos(
  limit_count int default 20,
  lookback_days int default 7,
  user_uuid uuid default null
)
returns table(
  id uuid, title text, description text, external_id text,
  thumbnail_url text, thumbnail_vertical_url text,
  sample_video_url text, product_url text, product_released_at timestamptz,
  performers jsonb, tags jsonb, score double precision,
  source text, image_urls text[]
)
language plpgsql security definer as $$
begin
  return query
  with user_likes as (
    select vpd.video_id, sum(vpd.likes)::double precision as total_likes
    from public.video_popularity_daily vpd
    where vpd.d >= (now() - make_interval(days => lookback_days))
    group by vpd.video_id
  ),
  best_rank as (
    select fr.video_id, min(fr.rank) as rank
    from public.fanza_rankings fr
    where fr.video_id is not null
    group by fr.video_id
  ),
  scored as (
    select coalesce(ul.video_id, br.video_id) as video_id,
      coalesce(ul.total_likes, 0)
        + case when br.rank is not null
          then (501 - least(br.rank, 500))::double precision / 500.0
          else 0
        end as total
    from user_likes ul
    full join best_rank br on br.video_id = ul.video_id
  ),
  top as (
    select v.id as video_id, s.total
    from scored s
    join public.videos v on v.id = s.video_id
    where v.delisted_at is null
      and v.sample_video_url is not null
      and v.source not in ('FANZA_ANIME')
      and (v.has_performer = true or v.source = 'FANZA_AMATEUR')
      and (user_uuid is null or not exists (
        select 1 from public.user_video_decisions uvd
        where uvd.user_id = user_uuid and uvd.video_id = v.id
      ))
    order by s.total desc
    limit limit_count
  )
  select
    v.id, v.title, v.description, v.external_id,
    v.thumbnail_url, v.thumbnail_vertical_url, v.sample_video_url,
    coalesce(v.affiliate_url, v.product_url), v.product_released_at,
    coalesce((
      select jsonb_agg(jsonb_build_object('id', p.id, 'name', p.name) order by p.name)
      from public.video_performers vp join public.performers p on p.id = vp.performer_id
      where vp.video_id = v.id
    ), '[]'::jsonb),
    coalesce((
      select jsonb_agg(jsonb_build_object('id', t.id, 'name', t.name) order by t.name)
      from public.video_tags vt join public.tags t on t.id = vt.tag_id
      left join public.tag_groups tg on tg.id = t.tag_group_id
      where vt.video_id = v.id and coalesce(tg.show_in_ui, true)
    ), '[]'::jsonb),
    top.total,
    v.source,
    v.image_urls
  from top
  join public.videos v on v.id = top.video_id
  order by top.total desc;
end;
$$;
