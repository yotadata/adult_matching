-- 女優×ジャンルのページ。仕様: docs/features/performer_tag_pages.md
-- ページは作品が 1 件あれば表示し、検索に出すのは条件を満たす組み合わせだけ

-- ページを作らないタグ: VR（サイトで再生できない）と、画質・配信形態（frontend/src/lib/specTags.ts と同じ）
create function public.performer_tag_excluded(p_name text) returns boolean
language sql immutable parallel safe as $$
  select p_name in (
    'VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR',
    'ハイビジョン', 'フルハイビジョン(FHD)', 'ハイビジョン(HD)', '4K', '独占配信', '配信専用', '配信専用素人', 'FANZA配信限定', '単体作品',
    '4時間以上作品', '4時間以上', '16時間以上作品', '特典画像付き', 'MGS限定特典映像', 'デジモ'
  )
$$;

-- 検索に出す条件（ここだけで管理する）: 5 作品以上で、女優の全作品の 8 割未満（女優ページと重なりすぎない）
create function public.performer_tag_indexable(p_count bigint, p_total bigint) returns boolean
language sql immutable parallel safe as $$
  select p_count >= 5 and p_count * 100 < p_total * 80
$$;

-- 女優の作品（VR を除く）。配信終了は performer_video_order に入らない
create function public.performer_tag_works(p_performer_id uuid)
returns table (video_id uuid, released_at timestamptz)
language sql stable as $$
  select o.video_id, o.released_at
  from public.performer_video_order o
  where o.performer_id = p_performer_id
    and not exists (
      select 1 from public.video_tags vt join public.tags t on t.id = vt.tag_id
      where vt.video_id = o.video_id and t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
    )
$$;

-- 女優ページから張るリンク
create function public.get_performer_genres(p_performer_id uuid)
returns table (tag_id uuid, name text, video_count bigint, indexable boolean)
language sql stable as $$
  with w as materialized (select video_id from public.performer_tag_works(p_performer_id)),
  total as (select count(*) n from w)
  select t.id, t.name, count(*), public.performer_tag_indexable(count(*), total.n)
  from w join public.video_tags vt on vt.video_id = w.video_id
  join public.tags t on t.id = vt.tag_id and not public.performer_tag_excluded(t.name)
  cross join total
  group by t.id, t.name, total.n
  order by count(*) desc, t.id
$$;

-- 1 ページ分。件数と一覧は同じ問い合わせから出すので食い違わない
create function public.get_performer_tag_page(p_performer_id uuid, p_tag_id uuid, p_offset int, p_limit int)
returns jsonb
language sql stable as $$
  with w as materialized (select video_id, released_at from public.performer_tag_works(p_performer_id)),
  m as materialized (
    select w.video_id, w.released_at from w
    join public.video_tags vt on vt.video_id = w.video_id and vt.tag_id = p_tag_id
    -- ページを作らないタグは 0 件にする（404）
    join public.tags t on t.id = vt.tag_id and not public.performer_tag_excluded(t.name)
  )
  select jsonb_build_object(
    'total', (select count(*) from m),
    'indexable', public.performer_tag_indexable((select count(*) from m), (select count(*) from w)),
    'first_released', (select min(released_at) from m where released_at > '-infinity'),
    'latest_released', (select max(released_at) from m where released_at > '-infinity'),
    'video_ids', coalesce((
      select jsonb_agg(video_id order by released_at desc, video_id desc)
      from (select video_id, released_at from m order by released_at desc, video_id desc offset p_offset limit p_limit) x
    ), '[]'),
    'series', coalesce((
      select jsonb_agg(jsonb_build_object('id', id, 'name', name, 'count', n) order by n desc, id)
      from (
        select e.id, e.name, count(*) n
        from m join public.catalog_video_order o on o.video_id = m.video_id
        join public.catalog_entities e on e.id = o.entity_id and e.kind = 'series' and e.status = 'published'
        group by e.id, e.name order by count(*) desc, e.id limit 10
      ) x
    ), '[]'),
    'costars', coalesce((
      select jsonb_agg(jsonb_build_object('id', id, 'name', name, 'count', n) order by n desc, id)
      from (
        select p.id, p.name, count(*) n
        from m join public.video_performers vp on vp.video_id = m.video_id and vp.performer_id <> p_performer_id
        join public.performers p on p.id = vp.performer_id and p.fanza_actress_id is not null
        group by p.id, p.name order by count(*) desc, p.id limit 10
      ) x
    ), '[]')
  )
$$;

-- 検索に出す組み合わせ。サイトマップと「このジャンルの女優」に使う
create table public.performer_tag_index (
  id uuid primary key default gen_random_uuid(),
  performer_id uuid not null references public.performers (id) on delete cascade,
  tag_id uuid not null references public.tags (id) on delete cascade,
  video_count bigint not null,
  latest_released timestamptz,
  -- サイトマップの lastmod。件数か最新の発売日が変わった日だけ動かす
  content_updated_at timestamptz not null default now(),
  unique (performer_id, tag_id)
);
create index performer_tag_index_tag_idx on public.performer_tag_index (tag_id, video_count desc);

create function public.refresh_performer_tag_index() returns void
language plpgsql security definer set search_path = '' as $$
begin
  create temp table performer_tag_next on commit drop as
  with vr as materialized (
    select vt.video_id from public.video_tags vt join public.tags t on t.id = vt.tag_id
    where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
  ), w as materialized (
    select o.performer_id, o.video_id, o.released_at
    from public.performer_video_order o
    join public.performers p on p.id = o.performer_id and p.fanza_actress_id is not null and p.merged_into is null
    where not exists (select 1 from vr where vr.video_id = o.video_id)
  ), total as (
    select performer_id, count(*) n from w group by performer_id
  ), pair as (
    select w.performer_id, vt.tag_id, count(*) n, nullif(max(w.released_at), '-infinity') latest
    from w join public.video_tags vt on vt.video_id = w.video_id
    join public.tags t on t.id = vt.tag_id and not public.performer_tag_excluded(t.name)
    group by w.performer_id, vt.tag_id
  )
  select pair.performer_id, pair.tag_id, pair.n, pair.latest
  from pair join total using (performer_id)
  where public.performer_tag_indexable(pair.n, total.n);

  delete from public.performer_tag_index i
  where not exists (select 1 from performer_tag_next x where x.performer_id = i.performer_id and x.tag_id = i.tag_id);

  -- 変わらない行は書かない
  insert into public.performer_tag_index as i (performer_id, tag_id, video_count, latest_released)
  select performer_id, tag_id, n, latest from performer_tag_next
  on conflict (performer_id, tag_id) do update set
    video_count = excluded.video_count, latest_released = excluded.latest_released, content_updated_at = now()
  where (i.video_count, i.latest_released) is distinct from (excluded.video_count, excluded.latest_released);

  drop table performer_tag_next;
end $$;

revoke all on function public.refresh_performer_tag_index() from public, anon, authenticated;
grant execute on function public.refresh_performer_tag_index() to service_role;

alter table public.performer_tag_index enable row level security;
create policy "read performer_tag_index" on public.performer_tag_index for select to anon, authenticated using (true);
revoke all on public.performer_tag_index from anon, authenticated;
grant select on public.performer_tag_index to anon, authenticated, service_role;

-- 毎日 JST 4:55 (UTC 19:55) に作り直す。pg_cron がない環境では登録しない
do $$
begin
  if exists (select 1 from pg_available_extensions where name = 'pg_cron') then
    create extension if not exists pg_cron with schema extensions;
    if exists (select 1 from cron.job where jobname = 'refresh_performer_tag_index') then
      perform cron.unschedule('refresh_performer_tag_index');
    end if;
    perform cron.schedule('refresh_performer_tag_index', '55 19 * * *', 'set statement_timeout = ''5min''; select public.refresh_performer_tag_index()');
  end if;
end $$;
