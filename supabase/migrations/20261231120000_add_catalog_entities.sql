-- メーカー・シリーズのページ用のテーブルと日次集計。設計: docs/seo/04_data_model.md
-- 公開するのは status = 'published' の行だけ

-- 選定の抽出（scripts/pilot_candidates/extract.sql）と同じ正規化
create function public.catalog_key(p_name text) returns text
language sql immutable parallel safe as $$
  select regexp_replace(lower(normalize(p_name, nfkc)), '\s', '', 'g')
$$;

create table public.catalog_entities (
  id uuid primary key default gen_random_uuid(),
  kind text not null check (kind in ('maker', 'series')),
  key text not null check (key <> ''),
  maker_key text not null default '',
  name text not null,
  status text not null default 'draft' check (status in ('draft', 'published', 'hidden')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (kind, key, maker_key),
  check ((kind = 'maker' and maker_key = '') or (kind = 'series' and maker_key <> ''))
);

-- 「メーカー（シリーズ）→ 発売日順の作品 ID」。一覧は読む量を OFFSET + 件数に抑える
create table public.catalog_video_order (
  entity_id uuid not null references public.catalog_entities (id) on delete cascade,
  video_id uuid not null,
  released_at timestamptz not null,
  primary key (entity_id, video_id)
);
create index catalog_video_order_listing_idx on public.catalog_video_order (entity_id, released_at, video_id);
create index catalog_video_order_video_idx on public.catalog_video_order (video_id);

create table public.catalog_stats (
  entity_id uuid primary key references public.catalog_entities (id) on delete cascade,
  video_count bigint not null,
  first_released timestamptz,
  latest_released timestamptz,
  by_source jsonb not null default '{}',
  top_performers jsonb not null default '[]',
  top_tags jsonb not null default '[]',
  content_hash text not null,
  content_updated_at timestamptz not null default now(),
  refreshed_at timestamptz not null default now()
);

-- 非公開にしていない対象の並び順と集計を作り直す。変わらない行は書かない
create function public.refresh_catalog() returns void
language plpgsql security definer set search_path = '' as $$
begin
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
      join public.performers p on p.id = vp.performer_id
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

  drop table catalog_members;
end $$;

revoke all on function public.refresh_catalog() from public, anon, authenticated;
grant execute on function public.refresh_catalog() to service_role;

-- 公開中の対象だけを誰でも読める。書き込みは service_role と集計の関数だけ
alter table public.catalog_entities enable row level security;
alter table public.catalog_video_order enable row level security;
alter table public.catalog_stats enable row level security;
create policy catalog_entities_read on public.catalog_entities
  for select to anon, authenticated using (status = 'published');
create policy catalog_video_order_read on public.catalog_video_order
  for select to anon, authenticated using (exists (select 1 from public.catalog_entities e where e.id = entity_id and e.status = 'published'));
create policy catalog_stats_read on public.catalog_stats
  for select to anon, authenticated using (exists (select 1 from public.catalog_entities e where e.id = entity_id and e.status = 'published'));
revoke all on public.catalog_entities, public.catalog_video_order, public.catalog_stats from anon, authenticated;
grant select on public.catalog_entities, public.catalog_video_order, public.catalog_stats to anon, authenticated;
grant select, insert, update, delete on public.catalog_entities, public.catalog_video_order, public.catalog_stats to service_role;

-- 毎日 JST 4:40 (UTC 19:40) に作り直す。pg_cron がない環境では登録しない
do $$
begin
  if exists (select 1 from pg_available_extensions where name = 'pg_cron') then
    create extension if not exists pg_cron with schema extensions;
    if exists (select 1 from cron.job where jobname = 'refresh_catalog') then
      perform cron.unschedule('refresh_catalog');
    end if;
    perform cron.schedule('refresh_catalog', '40 19 * * *', 'set statement_timeout = ''5min''; select public.refresh_catalog()');
  end if;
end $$;
