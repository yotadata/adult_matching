set role anon;
do $$
declare r jsonb := public.get_performer_discovery(public.pid(1)); t text;
begin
  select string_agg(x->>'name', ',') into t from jsonb_array_elements(r->'genres') x;
  assert t like 'ジャンルA,%' and t not like '%ハイビジョン%', 'ジャンル: ' || t;
  select string_agg(x->>'name', ',') into t from jsonb_array_elements(r->'costars') x;
  assert t = '共演の女優', '非表示の出演者を除く: ' || coalesce(t, '');
  select string_agg(x->>'name', ',') into t from jsonb_array_elements(r->'similar_performers') x;
  assert t = '近い女優', 'VR・総集編・リンクなし・弱い一致を除く: ' || coalesce(t, '');
  select string_agg(x->>'title', ',' order by x->>'title') into t from jsonb_array_elements(r->'videos') x;
  assert t = '出演者のない近い作品,近い女優の作品2', '出演者ごとに 1 件: ' || coalesce(t, '');
  assert r->>'first_released_at' < r->>'latest_released_at', '配信時期';
  r := public.get_performer_discovery(public.pid(6));
  assert r->'genres' = '[]' and r->'videos' = '[]' and r->>'first_released_at' is null, '作品がなければ空';
  r := public.get_performer_discovery(public.pid(4));
  assert r->'genres' = '[]', '非表示の出演者は空';
  raise notice 'get_performer_discovery: OK';
end $$;
