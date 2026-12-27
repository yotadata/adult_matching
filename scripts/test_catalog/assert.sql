do $$
declare m uuid; s uuid; t0 timestamptz;
begin
  select id into m from catalog_entities where kind = 'maker';
  select id into s from catalog_entities where kind = 'series';
  if (select video_count from catalog_stats where entity_id = m) <> 30 then raise exception 'メーカーの件数が違う'; end if;
  if (select video_count from catalog_stats where entity_id = s) <> 20 then raise exception 'シリーズの件数が違う'; end if;
  if (select top_performers->0->>'count' from catalog_stats where entity_id = m) <> '2' then raise exception '出演者の集計が違う'; end if;
  -- 変わらない再集計は lastmod を動かさず、発売が増えると動く
  update catalog_stats set content_updated_at = 'epoch';
  perform refresh_catalog();
  if (select max(content_updated_at) from catalog_stats) <> 'epoch' then raise exception '変化なしで更新日が動いた'; end if;
  update videos set delisted_at = now() where id = vid(30);
  perform refresh_catalog();
  if (select video_count from catalog_stats where entity_id = m) <> 29 then raise exception '配信終了が外れない'; end if;
  if (select content_updated_at from catalog_stats where entity_id = m) = 'epoch' then raise exception '更新日が動かない'; end if;
end $$;
set role anon;
do $$ begin
  if exists (select 1 from catalog_entities) or exists (select 1 from catalog_video_order) or exists (select 1 from catalog_stats) then
    raise exception '未公開が読めた';
  end if;
  begin
    perform public.refresh_catalog();
    raise exception 'anon が集計を実行できた';
  exception when insufficient_privilege then null;
  end;
end $$;
reset role;
update catalog_entities set status = 'published' where kind = 'maker';
set role anon;
do $$ begin
  if (select count(*) from catalog_entities) <> 1 or (select count(*) from catalog_video_order) <> 29 or (select count(*) from catalog_stats) <> 1 then
    raise exception '公開した対象だけが読める状態でない';
  end if;
end $$;
reset role;
