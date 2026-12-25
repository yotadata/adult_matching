set role anon;
do $$
declare r jsonb := public.get_similar_curators('me');
begin
  if jsonb_array_length(r) <> 1 or r->0->>'username' <> 'near' then
    raise exception '公開リストが近い near だけが返るはず: %', r;
  end if;
  if r->0->>'display_name' <> 'ニア' or r->0->'tags' <> '["共通ジャンル"]'::jsonb then
    raise exception '表示名か共通ジャンルが違う: %', r;
  end if;
  if public.get_similar_curators('nobody') <> '[]'::jsonb or public.get_similar_curators('hidden') <> '[]'::jsonb then
    raise exception '存在しない人・公開リストのない人には空を返すはず';
  end if;
end $$;
