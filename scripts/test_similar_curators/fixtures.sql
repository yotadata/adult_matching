-- me: 公開カスタムリスト / near: 公開いいねリストで好みが近い / far: 重ならない / hidden: 非公開のいいねのみ
insert into auth.users (id, raw_user_meta_data) values
  ('a0000000-0000-4000-8000-000000000001', '{"username":"me"}'),
  ('a0000000-0000-4000-8000-000000000002', '{"username":"near","display_name":"ニア"}'),
  ('a0000000-0000-4000-8000-000000000003', '{"username":"far"}'),
  ('a0000000-0000-4000-8000-000000000004', '{"username":"hidden"}');
insert into videos (id, external_id, title, source)
  select ('b0000000-0000-4000-8000-' || lpad(g::text, 12, '0'))::uuid, 'v' || g, 'v' || g, 'FANZA' from generate_series(1, 40) g;
insert into tags (id, name) values
  ('c0000000-0000-4000-8000-000000000001', '共通ジャンル'),
  ('c0000000-0000-4000-8000-000000000002', '別ジャンル');
insert into video_tags (video_id, tag_id)
  select id, case when substr(external_id, 2)::int <= 9 then 'c0000000-0000-4000-8000-000000000001'::uuid
                  else 'c0000000-0000-4000-8000-000000000002'::uuid end
  from videos where substr(external_id, 2)::int <= 12;
refresh materialized view related_tag_video_counts;
insert into public_lists (id, user_id, list_type, token) values
  ('e0000000-0000-4000-8000-000000000001', 'a0000000-0000-4000-8000-000000000001', 'custom', 't1'),
  ('e0000000-0000-4000-8000-000000000002', 'a0000000-0000-4000-8000-000000000002', 'liked', 't2'),
  ('e0000000-0000-4000-8000-000000000003', 'a0000000-0000-4000-8000-000000000003', 'liked', 't3');
insert into public_list_videos (list_id, video_id)
  select 'e0000000-0000-4000-8000-000000000001', id from videos where external_id in ('v1', 'v2', 'v3');
insert into user_video_decisions (user_id, video_id, decision_type)
  select u.id, v.id, 'grid_like' from auth.users u join videos v on
    (u.raw_user_meta_data->>'username' = 'near' and v.external_id in ('v4', 'v5', 'v6')) or
    (u.raw_user_meta_data->>'username' = 'far' and v.external_id in ('v10', 'v11', 'v12')) or
    (u.raw_user_meta_data->>'username' = 'hidden' and v.external_id in ('v1', 'v2', 'v3'));
-- 配信形式のタグは全員に付いていても共通点にしない
insert into tags (id, name) values ('c0000000-0000-4000-8000-000000000003', '独占配信');
insert into video_tags (video_id, tag_id)
  select id, 'c0000000-0000-4000-8000-000000000003' from videos where substr(external_id, 2)::int <= 12;
refresh materialized view related_tag_video_counts;
