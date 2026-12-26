-- ジャンルごとに video_tags を引くと、作品の多いジャンルを含むときに匿名の制限時間（3 秒）を超え、
-- 「人気ジャンル」の画像が出なかった。ランキング作品の側から 1 回だけ引く
create or replace function public.get_tag_covers(p_tag_ids uuid[])
returns jsonb
language sql stable security definer set search_path = public, pg_temp
as $$
  with ranked as materialized (
    select r.video_id, min(r.rank) as best_rank
    from fanza_rankings r join videos v on v.id = r.video_id
    where v.delisted_at is null and v.thumbnail_url is not null and v.sample_video_url is not null
      and v.source <> 'FANZA_ANIME'
    group by r.video_id
  ), pairs as materialized (
    select vt.tag_id, k.video_id, k.best_rank
    from ranked k
    -- offset 0 で作品ごとの索引引きに固定する
    cross join lateral (select tag_id from video_tags where video_id = k.video_id offset 0) vt
    where vt.tag_id = any(p_tag_ids[1:24])
  ), top as (
    select tag_id, video_id, best_rank,
      row_number() over (partition by tag_id order by best_rank, video_id) as n
    from pairs
  )
  select coalesce(jsonb_object_agg(tag_id, covers), '{}'::jsonb)
  from (
    select t.tag_id, jsonb_agg(jsonb_build_object(
      'id', v.id, 'source', v.source, 'thumbnail_url', v.thumbnail_url, 'image_urls', v.image_urls
    ) order by t.n) as covers
    from top t join videos v on v.id = t.video_id
    where t.n <= 6
    group by t.tag_id
  ) c
$$;
