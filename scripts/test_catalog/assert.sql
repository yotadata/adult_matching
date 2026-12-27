select refresh_catalog();
do $$
declare m uuid; s uuid;
begin
  if (select string_agg(kind || ':' || key, ',' order by kind, key) from catalog_entities where status = 'published')
     is distinct from 'maker:makera,maker:makerc,series:シリーズ' then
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
  -- 一度公開したら、条件（20 作品）を下回っても下げない
  update videos set delisted_at = now() where id in (select vid(i) from generate_series(15, 30) i);
  perform refresh_catalog();
  if (select (video_count, (select status from catalog_entities where id = m))::text from catalog_stats where entity_id = m) <> '(14,published)' then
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
  if exists (select 1 from catalog_entities where status <> 'published') or (select count(*) from catalog_entities) <> 2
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
