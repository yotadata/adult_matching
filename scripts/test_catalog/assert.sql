select refresh_catalog();
do $$
declare m uuid; s uuid;
begin
  if (select string_agg(kind || ':' || key, ',' order by kind, key) from catalog_entities where status = 'published')
     is distinct from 'maker:makera,maker:makerc,maker:makerd,series:シリーズ' then
    raise exception '公開される対象が違う: %', (select string_agg(kind || ':' || key, ',') from catalog_entities);
  end if;
  select id into m from catalog_entities where key = 'makera';
  select id into s from catalog_entities where kind = 'series';
  if (select video_count from catalog_stats where entity_id = m) <> 30 then raise exception 'メーカーの件数が違う'; end if;
  if (select video_count from catalog_stats where entity_id = s) <> 20 then raise exception 'シリーズの件数が違う'; end if;
  if (select jsonb_array_length(top_performers) from catalog_stats where entity_id = m) <> 1 then raise exception 'ページがない出演者が出ている'; end if;
  -- 変わらない再集計は lastmod を動かさず、配信終了で動く
  update catalog_stats set content_updated_at = 'epoch';
  perform refresh_catalog();
  if (select max(content_updated_at) from catalog_stats) <> 'epoch' then raise exception '変化なしで更新日が動いた'; end if;
  -- 一度公開したら、条件（10 作品）を下回っても下げない
  update videos set delisted_at = now() where id in (select vid(i) from generate_series(9, 30) i);
  perform refresh_catalog();
  if (select (video_count, (select status from catalog_entities where id = m))::text from catalog_stats where entity_id = m) <> '(8,published)' then
    raise exception '公開が維持されない';
  end if;
  if (select content_updated_at from catalog_stats where entity_id = m) = 'epoch' then raise exception '更新日が動かない'; end if;
  -- hidden は戻さない。作品が 0 件なら下げ、戻れば公開する
  update catalog_entities set status = 'hidden' where id = m;
  update videos set delisted_at = now() where maker = 'Maker C';
  perform refresh_catalog();
  if (select status from catalog_entities where id = m) <> 'hidden' then raise exception 'hidden が戻った'; end if;
  if (select status from catalog_entities where key = 'makerc') <> 'draft' then raise exception '作品がないのに公開中'; end if;
  update videos set delisted_at = null where maker = 'Maker C';
  perform refresh_catalog();
  if (select status from catalog_entities where key = 'makerc') <> 'published' then raise exception '公開に戻らない'; end if;
end $$;
set role anon;
do $$ begin
  if exists (select 1 from catalog_entities where status <> 'published') or (select count(*) from catalog_entities) <> 3
     or exists (select 1 from catalog_stats s where not exists (select 1 from catalog_entities e where e.id = s.entity_id)) then
    raise exception '非公開が読めた';
  end if;
  begin
    perform public.refresh_catalog();
    raise exception 'anon が集計を実行できた';
  exception when insufficient_privilege then null;
  end;
end $$;
reset role;
-- 代表作: ランキング最上位、なければ発売日が新しいもの。未発売とサムネイルなしは選ばない
do $$
declare m uuid := (select id from catalog_entities where key = 'makera');
  cover text := 'select cover_video_id from catalog_stats where entity_id = $1';
  got uuid;
begin
  update catalog_entities set status = 'published' where id = m;
  update videos set delisted_at = null where id in (select vid(i) from generate_series(1, 30) i);
  perform refresh_catalog();
  perform refresh_catalog_covers();
  execute cover into got using m;
  if got <> vid(1) then raise exception '最新作が代表にならない: %', got; end if;
  insert into fanza_rankings values (vid(5), 2), (vid(7), 9);
  perform refresh_catalog_covers();
  execute cover into got using m;
  if got <> vid(5) then raise exception 'ランキング上位が代表にならない: %', got; end if;
  update videos set thumbnail_url = '' where id = vid(5);
  perform refresh_catalog_covers();
  execute cover into got using m;
  if got <> vid(7) then raise exception 'サムネイルなしが代表になった: %', got; end if;
end $$;
