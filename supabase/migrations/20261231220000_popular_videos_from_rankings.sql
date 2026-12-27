-- 人気枠は FANZA ランキングの上位100件から抽選する。
-- サイトのいいねは使わない（件数が少なく、1件のいいねで全ゲストの先頭に固定されていた）。
-- 引数と戻り値は変えない。lookback_days は呼び出し側との互換のために残すだけで使わない
CREATE OR REPLACE FUNCTION public.get_popular_videos(limit_count integer DEFAULT 20, lookback_days integer DEFAULT 7, user_uuid uuid DEFAULT NULL::uuid)
RETURNS TABLE(id uuid, title text, description text, external_id text, thumbnail_url text, thumbnail_vertical_url text, sample_video_url text, product_url text, product_released_at timestamp with time zone, performers jsonb, tags jsonb, score double precision, source text, image_urls text[])
LANGUAGE plpgsql
SECURITY DEFINER
AS $function$
begin
  return query
  with best_rank as (
    select fr.video_id, min(fr.rank) as rank
    from public.fanza_rankings fr
    where fr.video_id is not null
    group by fr.video_id
  ),
  pool as (
    -- 条件で外してから上位を取る。判定が進んだ利用者には、次の順位の作品が入る
    select v.id as video_id, br.rank
    from best_rank br
    join public.videos v on v.id = br.video_id
    where v.delisted_at is null
      and v.sample_video_url is not null
      and v.source not in ('FANZA_ANIME')
      and (v.has_performer = true or v.source = 'FANZA_AMATEUR')
      and (user_uuid is null or not exists (
        select 1 from public.user_video_decisions uvd
        where uvd.user_id = user_uuid and uvd.video_id = v.id
      ))
      and not exists (
        select 1 from public.user_excluded_tags uet
        join public.video_tags vt on vt.tag_id = uet.tag_id
        where uet.user_id = user_uuid and vt.video_id = v.id
      )
    order by br.rank, v.id
    limit greatest(100, limit_count)
  ),
  picked as materialized (
    select p.video_id, p.rank, random() as draw
    from pool p
    order by draw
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
    (501 - least(picked.rank, 500))::double precision / 500.0,
    v.source,
    v.image_urls
  from picked
  join public.videos v on v.id = picked.video_id
  order by picked.draw;
end;
$function$;
