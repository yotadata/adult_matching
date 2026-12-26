set role anon;
do $$
declare r jsonb := public.get_recent_public_lists();
begin
  -- 公開中の custom で、見られる作品があり、作成者名のあるものだけが新着順で出る
  assert (select string_agg(e->>'token', ',' order by n) from jsonb_array_elements(r) with ordinality x(e, n)) = 'new,old', r::text;
  assert (r->0->>'video_count')::int = 1, '配信終了の作品は数えない';
  assert r->0->'cover'->>'thumbnail_url' = 'https://example.test/1.jpg', r::text;
  assert r->0->>'display_name' = 'bob', '表示名がなければユーザー名';
  assert not (r->0 ? 'user_id'), 'ユーザーの内部IDは返さない';
  assert jsonb_array_length(public.get_recent_public_lists(1, 1)) = 1;
end $$;
do $$
declare r jsonb := public.get_top_page_videos();
begin
  -- 複数のランキングに載る作品は最上位の順位で 1 回だけ出る
  assert (select string_agg(e->>'title', ',' order by n) from jsonb_array_elements(r) with ordinality x(e, n)) = '1位,2位', r::text;
  assert jsonb_array_length(public.get_top_page_videos(1)) = 1;
end $$;
