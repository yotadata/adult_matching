-- メーカー・シリーズの公開の下限を 20 作品から 10 作品に下げる。仕様: docs/features/catalog_pages.md
-- 関数の中身は 20261231150000 と同じで、作品数の条件だけを変える。次の日次ジョブ（JST 4:40）から公開する
create or replace function public.refresh_catalog() returns void
language plpgsql security definer set search_path = '' as $$
begin
  -- 条件を満たすメーカー・シリーズを公開する。hidden にした対象は戻さない
  with vr as materialized (
    select vt.video_id from public.video_tags vt join public.tags t on t.id = vt.tag_id
    where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
  ), v as materialized (
    select public.catalog_key(v.maker) mk, v.maker,
      nullif(public.catalog_key(coalesce(v.series, '')), '') sk, v.series,
      coalesce(v.product_released_at >= now() - interval '365 days', false) recent,
      (coalesce(v.thumbnail_url, '') <> '' and coalesce(v.product_url, '') <> '') listable,
      coalesce(v.sample_video_url, '') <> '' sample
    from public.videos v
    where coalesce(v.maker, '') <> '' and v.source <> 'FANZA_ANIME' and v.delisted_at is null
      and (v.product_released_at is null or v.product_released_at <= now())
      and not exists (select 1 from vr where vr.video_id = v.id)
  ), shared as (
    select sk from v where sk is not null group by sk having count(distinct mk) > 1
  ), g as materialized (
    select kind, key, maker_key, mode() within group (order by name collate "C") name,
      count(*) works, count(*) filter (where recent) recent_works,
      count(*) filter (where listable) listable_works, count(*) filter (where sample) sample_works
    from (
      select 'maker' kind, mk key, '' maker_key, maker name, recent, listable, sample from v
      union all
      select 'series', sk, mk, series, recent, listable, sample from v
      where sk is not null and sk <> '----' and sk not in (select sk from shared)
    ) m group by kind, key, maker_key
  )
  insert into public.catalog_entities as e (kind, key, maker_key, name, status)
  select g.kind, g.key, g.maker_key, g.name, 'published'
  from g left join g mk on g.kind = 'series' and mk.kind = 'maker' and mk.key = g.maker_key
  -- 公開の条件（ここだけで管理する）
  where g.key <> '' and char_length(g.key) >= 3
    and g.works >= 10
    and g.recent_works >= 1
    and g.listable_works * 100 >= g.works * 80
    and g.sample_works * 100 >= g.works * 80
    -- メーカーの作品のほとんどを占めるシリーズは、メーカーのページと中身が重なる
    and (g.kind = 'maker' or g.works * 100 < mk.works * 80)
  on conflict (kind, key, maker_key) do update set name = excluded.name,
    status = case when e.status = 'draft' then 'published' else e.status end, updated_at = now()
  where e.status = 'draft' or (e.status = 'published' and e.name <> excluded.name);

  create temp table catalog_members on commit drop as
  with vr as materialized (
    select vt.video_id from public.video_tags vt join public.tags t on t.id = vt.tag_id
    where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
  ), v as materialized (
    select v.id, coalesce(v.product_released_at, '-infinity') released_at, v.source,
      public.catalog_key(v.maker) mk, nullif(public.catalog_key(coalesce(v.series, '')), '') sk
    from public.videos v
    where coalesce(v.maker, '') <> '' and v.source <> 'FANZA_ANIME' and v.delisted_at is null
      and not exists (select 1 from vr where vr.video_id = v.id)
  )
  select e.id entity_id, v.id video_id, v.released_at, v.source
  from public.catalog_entities e join v on v.mk = e.key
  where e.kind = 'maker' and e.status <> 'hidden'
  union all
  select e.id, v.id, v.released_at, v.source
  from public.catalog_entities e join v on v.sk = e.key and v.mk = e.maker_key
  where e.kind = 'series' and e.status <> 'hidden';

  delete from public.catalog_video_order o
  where not exists (select 1 from catalog_members m where m.entity_id = o.entity_id and m.video_id = o.video_id);
  insert into public.catalog_video_order as o (entity_id, video_id, released_at)
  select entity_id, video_id, released_at from catalog_members
  on conflict (entity_id, video_id) do update set released_at = excluded.released_at
  where o.released_at <> excluded.released_at;

  delete from public.catalog_stats s
  where not exists (select 1 from catalog_members m where m.entity_id = s.entity_id);

  with base as (
    select entity_id, count(*) n,
      min(released_at) filter (where released_at > '-infinity') first_released,
      max(released_at) filter (where released_at > '-infinity') latest_released
    from catalog_members group by entity_id
  ), src as (
    select entity_id, jsonb_object_agg(source, n) by_source
    from (select entity_id, source, count(*) n from catalog_members group by 1, 2) x group by entity_id
  ), perf as (
    select entity_id, jsonb_agg(jsonb_build_object('id', id, 'name', name, 'count', n) order by n desc, id) items
    from (
      select m.entity_id, p.id, p.name, count(*) n, row_number() over (partition by m.entity_id order by count(*) desc, p.id) r
      from catalog_members m
      join public.video_performers vp on vp.video_id = m.video_id
      join public.performers p on p.id = vp.performer_id and p.fanza_actress_id is not null  -- ページがない出演者は出さない
      group by m.entity_id, p.id, p.name
    ) x where r <= 10 group by entity_id
  ), tag as (
    select entity_id, jsonb_agg(jsonb_build_object('id', id, 'name', name, 'count', n) order by n desc, id) items
    from (
      select m.entity_id, t.id, t.name, count(*) n, row_number() over (partition by m.entity_id order by count(*) desc, t.id) r
      from catalog_members m
      join public.video_tags vt on vt.video_id = m.video_id
      join public.tags t on t.id = vt.tag_id
      group by m.entity_id, t.id, t.name
    ) x where r <= 10 group by entity_id
  ), head as (
    select entity_id, string_agg(video_id::text, ',' order by released_at desc, video_id desc) ids
    from (
      select entity_id, video_id, released_at, row_number() over (partition by entity_id order by released_at desc, video_id desc) r
      from catalog_members
    ) x where r <= 24 group by entity_id
  )
  insert into public.catalog_stats as s (entity_id, video_count, first_released, latest_released, by_source, top_performers, top_tags, content_hash)
  select b.entity_id, b.n, b.first_released, b.latest_released, src.by_source,
    coalesce(perf.items, '[]'), coalesce(tag.items, '[]'), md5(b.n::text || ':' || head.ids)
  from base b join src using (entity_id) join head using (entity_id)
  left join perf using (entity_id) left join tag using (entity_id)
  on conflict (entity_id) do update set
    video_count = excluded.video_count, first_released = excluded.first_released, latest_released = excluded.latest_released,
    by_source = excluded.by_source, top_performers = excluded.top_performers, top_tags = excluded.top_tags,
    -- サイトマップの lastmod に使うので、件数か一覧の先頭が変わった日だけ動かす
    content_updated_at = case when s.content_hash <> excluded.content_hash then now() else s.content_updated_at end,
    content_hash = excluded.content_hash, refreshed_at = now();

  -- 作品がなくなった対象は下げる（集計がないまま公開しない）。条件を満たせば次の実行で戻る
  update public.catalog_entities e set status = 'draft', updated_at = now()
  where e.status = 'published' and not exists (select 1 from catalog_members m where m.entity_id = e.id);

  drop table catalog_members;
end $$;

