-- get_similar_curators: 配信形式のタグを共通点に数えない
create or replace function public.get_similar_curators(p_username text, p_limit integer default 6)
returns jsonb
language sql
stable
security definer
set search_path = public, pg_temp
as $$
with target as (
  select id from auth.users where raw_user_meta_data->>'username' = p_username limit 1
),
owners as (
  select o.user_id, u.raw_user_meta_data->>'username' as username,
         coalesce(nullif(u.raw_user_meta_data->>'display_name', ''), u.raw_user_meta_data->>'username') as display_name
  from (
    select user_id, max(updated_at) as updated_at from public_lists
    where is_active and user_id <> (select id from target)
    group by user_id order by 2 desc nulls last limit 200
  ) o
  join auth.users u on u.id = o.user_id
  where u.raw_user_meta_data->>'username' <> ''
  union all
  select id, null, null from target
),
items as (
  select o.user_id, i.video_id
  from owners o
  cross join lateral (
    select video_id from (
      select plv.video_id, plv.added_at as at
      from public_lists pl join public_list_videos plv on plv.list_id = pl.id
      where pl.user_id = o.user_id and pl.is_active and pl.list_type = 'custom'
      union all
      select d.video_id, d.created_at
      from user_video_decisions d
      where d.user_id = o.user_id and d.decision_type in ('swipe_like', 'grid_like')
        and exists (select 1 from public_lists pl where pl.user_id = o.user_id and pl.is_active and pl.list_type = 'liked')
    ) x
    group by video_id order by max(at) desc limit 200
  ) i
),
sizes as (
  select user_id, count(*)::float as n from items group by user_id having count(*) >= 3
),
total as (
  -- 毎回数え上げないよう統計の概数を使う（未解析の DB だけ数える）
  select case when c.reltuples > 0 then c.reltuples::float
              else greatest((select count(*) from videos), 1)::float end as n
  from pg_class c where c.oid = 'public.videos'::regclass
),
features as (
  -- ありふれたジャンル（画質や配信形式など）ほど軽くする
  select i.user_id, 'tag' as kind, t.id::text as id, t.name,
         count(*) / s.n * greatest(ln((select n from total) / greatest(c.video_count, 1)), 0) as w
  from items i
  join sizes s on s.user_id = i.user_id
  join video_tags vt on vt.video_id = i.video_id
  join tags t on t.id = vt.tag_id
  join related_tag_video_counts c on c.tag_id = t.id
  -- 配信形式・画質・尺は好みを表さないので除く
  where t.name !~ '(独占配信|配信専用|単体作品|ハイビジョン|^4K|^VR|時間以上作品|期間限定|セール)'
  group by i.user_id, t.id, t.name, c.video_count, s.n
  union all
  select i.user_id, 'performer', p.id::text, p.name,
         count(*) / s.n * ln(greatest((select n from total) / 100, 2))
  from items i
  join sizes s on s.user_id = i.user_id
  join video_performers vp on vp.video_id = i.video_id
  join performers p on p.id = vp.performer_id and p.fanza_actress_id is not null
  group by i.user_id, p.id, p.name, s.n
),
norms as (
  select user_id, sqrt(sum(w * w)) as norm from features group by user_id
),
shared as (
  select o.user_id, o.kind, o.name, m.w * o.w as score
  from features m
  join features o on o.kind = m.kind and o.id = m.id and o.user_id <> m.user_id
  where m.user_id = (select id from target) and m.w * o.w > 0
),
ranked as (
  select s.user_id,
         sum(s.score) / (n.norm * (select norm from norms where user_id = (select id from target))) as similarity,
         (array_agg(s.name order by s.score desc, s.name) filter (where s.kind = 'tag'))[1:3] as tags,
         (array_agg(s.name order by s.score desc, s.name) filter (where s.kind = 'performer'))[1:3] as performers
  from shared s join norms n on n.user_id = s.user_id
  group by s.user_id, n.norm
  order by similarity desc, s.user_id
  limit least(greatest(p_limit, 0), 12)
)
select coalesce(jsonb_agg(jsonb_build_object(
  'username', o.username,
  'display_name', o.display_name,
  'avatar_url', up.avatar_url,
  'tags', coalesce(to_jsonb(r.tags), '[]'::jsonb),
  'performers', coalesce(to_jsonb(r.performers), '[]'::jsonb)
) order by r.similarity desc, r.user_id), '[]'::jsonb)
from ranked r
join owners o on o.user_id = r.user_id
left join user_profiles up on up.user_id = r.user_id
$$;

revoke all on function public.get_similar_curators(text, integer) from public;
grant execute on function public.get_similar_curators(text, integer) to anon, authenticated, service_role;
