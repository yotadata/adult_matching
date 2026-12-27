set role anon;
create temp view r as
  select x->>'section' as section, (x->>'pos')::int as pos, x->>'title' as title
  from jsonb_array_elements(public.get_related_videos(public.vid(1), 6)) x;
do $$
declare n int; t text;
begin
  select count(*) into n from r where section = 'series';
  assert n = 6, 'シリーズは 6 件で打ち切る: ' || n;
  select string_agg(title, ',') into t from r where section = 'performer';
  assert t = '同じ出演者の作品', '総集編・VR・同題・リンクなしを除く: ' || coalesce(t, '');
  select string_agg(title, ',') into t from r where section = 'similar';
  assert t = '内容が近い作品', '弱い一致で埋めない: ' || coalesce(t, '');
  assert not exists (select 1 from r where title like '基準の作品%'), '表示中の作品と同題を除く';
  assert (select count(*) = count(distinct title) from r), '重複しない';
  assert not exists (
    select 1 from jsonb_array_elements(public.get_related_videos(public.vid(40))) x where x->>'section' = 'performer'
  ), '出演者 6 人以上の作品は出演者経路を使わない';
  assert public.get_related_videos(gen_random_uuid()) = '[]'::jsonb, '存在しない作品は空';
  assert jsonb_array_length(public.get_related_videos(public.vid(1), 1)) = 3, 'p_limit は区分ごと';
  raise notice 'get_related_videos: OK';
end $$;
do $$ begin
  assert (select relkind from pg_class where oid = 'public.tag_video_counts'::regclass) = 'v', '既存のビューは変えない';
end $$;
