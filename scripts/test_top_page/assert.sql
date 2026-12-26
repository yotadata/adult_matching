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

reset role;
do $$
begin
  assert public.set_performer_rubies('[{"id":"101","image":"https://example.test/a.jpg"},{"id":"102","image":"https://example.test/b.jpg"},{"id":"103","image":"http://example.test/c.jpg"}]') = 2, 'https 以外は入れない';
  -- 画像のない取り込みで消さない
  assert public.set_performer_rubies('[{"id":"101"}]') = 0;
end $$;
set role anon;
do $$
declare r jsonb := public.get_popular_performers();
begin
  assert (select string_agg(e->>'name', ',' order by n) from jsonb_array_elements(r) with ordinality x(e, n)) = '一位の人,二位の人', r::text;
  r := public.get_tag_covers(array['00000000-0000-4000-8000-0000000000f1'::uuid]);
  assert jsonb_array_length(r->'00000000-0000-4000-8000-0000000000f1') = 2, r::text;
  assert r->'00000000-0000-4000-8000-0000000000f1'->0->>'id' = '00000000-0000-4000-8000-0000000000d1';
end $$;
