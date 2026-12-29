-- 「みんなのリスト」。作成者がタイトルを付けて作ったリスト（custom）だけを新着順で返す。
-- いいねの自動リスト（liked）は URL を渡した相手向けの共有なので、一覧には載せない。
create or replace function public.get_recent_public_lists(p_limit integer default 48, p_offset integer default 0)
returns jsonb
language sql
stable
security definer
set search_path = public, pg_temp
as $$
  select coalesce(jsonb_agg(to_jsonb(r) - 'created_at' order by r.created_at desc, r.token), '[]'::jsonb)
  from (
    select
      pl.token,
      pl.title,
      pl.created_at,
      u.raw_user_meta_data->>'username' as username,
      coalesce(nullif(u.raw_user_meta_data->>'display_name', ''), u.raw_user_meta_data->>'username') as display_name,
      s.video_count,
      -- 表紙は並び順で最初の作品。画像の選び方は画面側（resolveThumbnail）にそろえる
      s.cover,
      (select count(*) from list_likes ll where ll.list_id = pl.id) as like_count
    from public_lists pl
    join auth.users u on u.id = pl.user_id
    cross join lateral (
      select
        count(*) as video_count,
        jsonb_agg(jsonb_build_object('source', v.source, 'thumbnail_url', v.thumbnail_url, 'image_urls', v.image_urls)
                  order by plv.sort_order, plv.added_at) -> 0 as cover
      from public_list_videos plv
      join videos v on v.id = plv.video_id
      where plv.list_id = pl.id and v.delisted_at is null
    ) s
    where pl.is_active
      and pl.list_type = 'custom'
      and u.raw_user_meta_data->>'username' <> ''
      and s.video_count > 0
    order by pl.created_at desc, pl.token
    limit least(greatest(p_limit, 1), 100)
    offset greatest(p_offset, 0)
  ) r
$$;

revoke execute on function public.get_recent_public_lists(integer, integer) from public;
grant execute on function public.get_recent_public_lists(integer, integer) to anon, authenticated, service_role;

-- トップページの「人気の作品」。FANZA のランキング順（週次更新）で、見られる作品だけを返す
create or replace function public.get_top_page_videos(p_limit integer default 8)
returns jsonb
language sql
stable
security definer
set search_path = public, pg_temp
as $$
  select coalesce(jsonb_agg(to_jsonb(r) - 'best_rank' order by r.best_rank, r.id), '[]'::jsonb)
  from (
    select v.id, v.title, v.source, v.thumbnail_url, v.image_urls, k.best_rank
    from (
      select video_id, min(rank) as best_rank from fanza_rankings
      where video_id is not null group by video_id
    ) k
    join videos v on v.id = k.video_id
    where v.delisted_at is null
      and v.sample_video_url is not null
      and v.thumbnail_url is not null
      and v.source <> 'FANZA_ANIME'
    order by k.best_rank, v.id
    limit least(greatest(p_limit, 1), 24)
  ) r
$$;

revoke execute on function public.get_top_page_videos(integer) from public;
grant execute on function public.get_top_page_videos(integer) to anon, authenticated, service_role;
