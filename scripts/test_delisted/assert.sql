-- リポジトリの get_videos_feed は列名 id が曖昧になるため、テストでは列を優先する
set plpgsql.variable_conflict = use_column;
do $$
declare t uuid; before bigint;
begin
  perform add_video(n, 'sample ' || n, null, array['tag-a'], array['performer-a']) from generate_series(901, 903) n;
  update videos set sample_video_url = 'https://example.test/' || external_id || '.mp4' where id in (vid(901), vid(902), vid(903));
  select id into t from tags where name = 'tag-a';
  select video_count into before from tag_video_totals where tag_id = t;
  assert before = 3;

  -- 1 回目の欠け、同じ日の 2 回目では終了にしない
  assert record_video_availability(vid(901), false) = 1;
  assert record_video_availability(vid(901), false) = 1;
  assert (select delisted_at from videos where id = vid(901)) is null;
  update video_availability set checked_at = now() - interval '1 day' where video_id = vid(901);
  assert (select id from get_videos_to_check(10) limit 1) = vid(901), '欠けた作品を先に確認する';

  -- 反映しない設定では回数だけ増える
  assert record_video_availability(vid(901), false, false) = 2;
  assert (select delisted_at from videos where id = vid(901)) is null;
  update video_availability set checked_at = now() - interval '1 day' where video_id = vid(901);
  perform record_video_availability(vid(901), false);
  assert (select delisted_at from videos where id = vid(901)) is not null;

  -- 並び順テーブル・件数・一覧系の関数から抜ける
  assert (select video_count from tag_video_totals where tag_id = t) = 2;
  assert not exists (select 1 from tag_video_order where video_id = vid(901));
  assert not exists (select 1 from performer_video_order where video_id = vid(901));
  assert not exists (select 1 from get_videos_feed(100) f where f.id = vid(901));
  assert (select count(*) from get_videos_feed(100)) = 2;
  assert not exists (select 1 from get_popular_videos(10) f where f.id = vid(901));
  assert not exists (select 1 from get_videos_by_tags(array[t]) f where f.id = vid(901));
  assert position(vid(901)::text in explore_videos(p_maker => null, p_limit => 100)::text) = 0;
  assert position(vid(901)::text in explore_videos(p_query => 'sample', p_maker => null)::text) = 0;
  assert position(vid(901)::text in get_related_videos(vid(902), 6)::text) = 0;

  -- 取り込みがタグを入れ直しても戻らない
  update video_tags set tag_id = tag_id where video_id = vid(901);
  assert not exists (select 1 from tag_video_order where video_id = vid(901));

  -- 再び掲載されたら戻る
  perform record_video_availability(vid(901), true);
  assert (select delisted_at from videos where id = vid(901)) is null;
  assert (select video_count from tag_video_totals where tag_id = t) = 3;
  assert exists (select 1 from performer_video_order where video_id = vid(901));
end $$;

do $$ begin
  assert not has_function_privilege('anon', 'record_video_availability(uuid, boolean, boolean)', 'execute');
  assert not has_table_privilege('anon', 'video_availability', 'select');
end $$;
