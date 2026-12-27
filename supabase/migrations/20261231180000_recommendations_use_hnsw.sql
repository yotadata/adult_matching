-- ログイン中の類似作品検索が全件走査になり、本番で実行時間の上限（8秒）を超えていた。
-- HNSW インデックス（コサイン距離）を使う形にする。
-- 本番の定義はリポジトリと違っていたので、本番の定義（2026-12-27 取得）を元にする。
-- 新しい DB とは戻り値の列が違うので、作り直す
drop function if exists public.get_videos_recommendations(uuid, integer);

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
begin
  candidate_limit := page_limit * 5;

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

grant execute on function public.get_videos_recommendations(uuid, integer) to anon, authenticated, service_role;
