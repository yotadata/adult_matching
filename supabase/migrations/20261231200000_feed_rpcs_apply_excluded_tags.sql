-- スワイプ・おすすめの類似作品、人気、タグ指定の各枠で、利用者の除外タグを反映する（ランダム枠の get_videos_feed は対応済み）
-- 引数と戻り値は変えない。定義は本番のものを元にした

CREATE OR REPLACE FUNCTION public.get_popular_videos(limit_count integer DEFAULT 20, lookback_days integer DEFAULT 7, user_uuid uuid DEFAULT NULL::uuid)
 RETURNS TABLE(id uuid, title text, description text, external_id text, thumbnail_url text, thumbnail_vertical_url text, sample_video_url text, product_url text, product_released_at timestamp with time zone, performers jsonb, tags jsonb, score double precision, source text, image_urls text[])
 LANGUAGE plpgsql
 SECURITY DEFINER
AS $function$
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
      and not exists (
        select 1 from public.user_excluded_tags uet
        join public.video_tags vt on vt.tag_id = uet.tag_id
        where uet.user_id = user_uuid and vt.video_id = v.id
      )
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
$function$
;

CREATE OR REPLACE FUNCTION public.get_videos_by_tags(tag_ids uuid[], exclude_ids uuid[] DEFAULT '{}'::uuid[], p_limit integer DEFAULT 20)
 RETURNS TABLE(id uuid, title text, external_id text, thumbnail_url text, thumbnail_vertical_url text, sample_video_url text, product_url text, product_released_at timestamp with time zone, performers jsonb, tags jsonb, source text, image_urls text[])
 LANGUAGE plpgsql
 SECURITY DEFINER
AS $function$
BEGIN
  RETURN QUERY
  SELECT v.id, v.title, v.external_id,
    v.thumbnail_url, v.thumbnail_vertical_url, v.sample_video_url,
    coalesce(v.affiliate_url, v.product_url), v.product_released_at,
    coalesce((
      SELECT jsonb_agg(jsonb_build_object('id', p.id, 'name', p.name))
      FROM public.video_performers vp JOIN public.performers p ON p.id = vp.performer_id and p.fanza_actress_id is not null
      WHERE vp.video_id = v.id
    ), '[]'::jsonb),
    coalesce((
      SELECT jsonb_agg(jsonb_build_object('id', t.id, 'name', t.name))
      FROM public.video_tags vt JOIN public.tags t ON t.id = vt.tag_id
      LEFT JOIN public.tag_groups tg ON tg.id = t.tag_group_id
      WHERE vt.video_id = v.id AND coalesce(tg.show_in_ui, true)
    ), '[]'::jsonb),
    v.source,
    v.image_urls
  FROM public.videos v
  WHERE v.delisted_at IS NULL AND v.sample_video_url IS NOT NULL
    AND v.source NOT IN ('FANZA_ANIME')
    AND (v.has_performer = true OR v.source = 'FANZA_AMATEUR')
    AND (array_length(exclude_ids, 1) IS NULL OR v.id != ALL(exclude_ids))
    AND EXISTS (SELECT 1 FROM public.video_tags vt WHERE vt.video_id = v.id AND vt.tag_id = ANY(tag_ids))
    AND NOT EXISTS (
      SELECT 1 FROM public.user_excluded_tags uet
      JOIN public.video_tags vt ON vt.tag_id = uet.tag_id
      WHERE uet.user_id = auth.uid() AND vt.video_id = v.id
    )
  ORDER BY random()
  LIMIT p_limit;
END;
$function$
;

CREATE OR REPLACE FUNCTION public.get_videos_recommendations(user_uuid uuid, page_limit integer DEFAULT 20)
 RETURNS TABLE(id uuid, title text, description text, external_id text, thumbnail_url text, thumbnail_vertical_url text, sample_video_url text, product_url text, product_released_at timestamp with time zone, performers jsonb, tags jsonb, score double precision, model_version text)
 LANGUAGE plpgsql
 SECURITY DEFINER
 SET search_path TO 'public'
AS $function$
declare
  user_vec halfvec(128);
  approx_vec halfvec(128);
  latest_version text;
  candidate_limit int;
  excluded_tag_ids uuid[];
begin
  candidate_limit := page_limit * 5;

  select array_agg(uet.tag_id) into excluded_tag_ids
  from public.user_excluded_tags uet where uet.user_id = user_uuid;

  select avg(ve.embedding)::halfvec(128) into approx_vec
  from (
    select uvd.video_id from public.user_video_decisions uvd
    where uvd.user_id = user_uuid and uvd.decision_type in ('swipe_like', 'grid_like')
    order by uvd.created_at desc limit 200
  ) recent_likes
  join public.video_embeddings ve on ve.video_id = recent_likes.video_id;

  if approx_vec is null then
    select ue.embedding into user_vec from public.user_embeddings ue where ue.user_id = user_uuid;
  end if;

  user_vec := coalesce(approx_vec, user_vec);
  if user_vec is null then return; end if;

  select ve.model_version into latest_version
  from public.video_embeddings ve where ve.model_version is not null
  order by ve.updated_at desc limit 1;

  -- 除外で減る分を見込み、件数が足りなければ探索を続ける
  perform set_config('hnsw.ef_search', '200', true);
  perform set_config('hnsw.iterative_scan', 'relaxed_order', true);

  return query
  -- 先に近い順の候補だけをインデックス（コサイン距離）で拾う。videos を結合してから並べると全件走査になる。
  -- ベクトルは長さ1なので、順位は L2 距離と同じ。score の値は変えない
  with nearest as materialized (
    select ve.video_id, ve.model_version,
      ve.embedding <=> user_vec as distance,
      1 - (ve.embedding <-> user_vec) as raw_score
    from public.video_embeddings ve
    where (latest_version is null or ve.model_version = latest_version)
      and not exists (
        select 1 from public.user_video_decisions uvd
        where uvd.video_id = ve.video_id and uvd.user_id = user_uuid
      )
      -- 除外タグはここで外す。後で外すと件数が足りなくなる
      and (excluded_tag_ids is null or not exists (
        select 1 from public.video_tags vt
        where vt.video_id = ve.video_id and vt.tag_id = any(excluded_tag_ids)
      ))
    order by ve.embedding <=> user_vec
    limit candidate_limit * 3 / 2
  ),
  candidates as (
    select
      v.id, v.title, v.description, v.external_id,
      v.thumbnail_url, v.thumbnail_vertical_url, v.sample_video_url,
      coalesce(v.affiliate_url, v.product_url) as product_url,
      v.product_released_at,
      coalesce(v.maker, 'unknown') as maker,
      coalesce((
        select jsonb_agg(jsonb_build_object('id', p.id, 'name', p.name) order by p.name)
        from public.video_performers vp join public.performers p on p.id = vp.performer_id and p.fanza_actress_id is not null
        where vp.video_id = v.id
      ), '[]'::jsonb) as performers,
      coalesce((
        select jsonb_agg(jsonb_build_object('id', t.id, 'name', t.name) order by t.name)
        from public.video_tags vt join public.tags t on t.id = vt.tag_id
        left join public.tag_groups tg on tg.id = t.tag_group_id
        where vt.video_id = v.id and coalesce(tg.show_in_ui, true)
      ), '[]'::jsonb) as tags,
      n.raw_score,
      n.model_version
    from nearest n
    join public.videos v on v.id = n.video_id
    where v.delisted_at IS NULL AND v.sample_video_url IS NOT NULL
    order by n.distance
    limit candidate_limit
  ),
  ranked as (
    select *,
      raw_score / (1.0 + (row_number() over (partition by maker order by raw_score desc) - 1) * 0.3) as diversified_score
    from candidates
  )
  select r.id, r.title, r.description, r.external_id,
    r.thumbnail_url, r.thumbnail_vertical_url, r.sample_video_url,
    r.product_url, r.product_released_at,
    r.performers, r.tags,
    r.diversified_score as score, r.model_version
  from ranked r
  order by r.diversified_score desc
  limit page_limit;
end;
$function$
;
