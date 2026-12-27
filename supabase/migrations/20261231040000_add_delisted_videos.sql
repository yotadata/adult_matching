-- 配信元で取り下げられた作品（配信終了）の記録と、一覧・推薦からの除外。
-- 作品の行は消さない（いいねや公開リストから抜け落ちるため）。仕様: docs/features/delisted_videos.md

alter table public.videos add column delisted_at timestamptz;

-- 確認の履歴。videos を毎回更新しないように分ける
create table public.video_availability (
  video_id uuid primary key references public.videos (id) on delete cascade,
  checked_at timestamptz not null,
  miss_count integer not null default 0
);
create index video_availability_checked_idx on public.video_availability (checked_at);
alter table public.video_availability enable row level security;
revoke all on public.video_availability from anon, authenticated;
grant select, insert, update, delete on public.video_availability to service_role;

-- 1 件の確認結果を反映する。別の日に 2 回続けて見つからなければ配信終了。再び見つかれば戻す
create function public.record_video_availability(p_video_id uuid, p_found boolean, p_apply boolean default true)
returns integer language plpgsql security definer set search_path = '' as $$
declare
  misses integer;
begin
  insert into public.video_availability as a (video_id, checked_at, miss_count)
  values (p_video_id, now(), case when p_found then 0 else 1 end)
  on conflict (video_id) do update set
    miss_count = case
      when p_found then 0
      when a.miss_count > 0 and a.checked_at > now() - interval '20 hours' then a.miss_count
      else a.miss_count + 1 end,
    checked_at = case
      when not p_found and a.miss_count > 0 and a.checked_at > now() - interval '20 hours' then a.checked_at
      else now() end
  returning a.miss_count into misses;

  if p_found then
    update public.videos set delisted_at = null where id = p_video_id and delisted_at is not null;
  elsif p_apply and misses >= 2 then
    update public.videos set delisted_at = now() where id = p_video_id and delisted_at is null;
  end if;
  return misses;
end $$;

-- 今日確認する作品。1 回欠けたもの → 目につきやすいもの → 確認が古いものの順
create function public.get_videos_to_check(p_limit integer)
returns table (id uuid, external_id text, suspect boolean)
language sql stable security definer set search_path = '' as $$
  with suspects as (
    select a.video_id as id, 0 as priority, a.checked_at
    from public.video_availability a
    join public.videos v on v.id = a.video_id
    where a.miss_count > 0 and v.delisted_at is null and a.checked_at <= now() - interval '20 hours'
    order by a.checked_at limit p_limit
  ),
  visible as (
    select s.video_id as id, 1 as priority, a.checked_at
    from (
      select video_id from public.fanza_rankings where video_id is not null
      union select video_id from public.public_list_videos
      union select video_id from public.user_video_decisions
        where decision_type in ('swipe_like', 'grid_like') and created_at > now() - interval '90 days'
    ) s
    left join public.video_availability a on a.video_id = s.video_id
    where a.checked_at is null or a.checked_at <= now() - interval '7 days'
    order by a.checked_at nulls first limit p_limit
  ),
  never as (
    select v.id, 2 as priority, null::timestamptz as checked_at
    from public.videos v
    where v.source like 'FANZA%'
      and not exists (select 1 from public.video_availability a where a.video_id = v.id)
    limit p_limit
  ),
  oldest as (
    select a.video_id as id, 3 as priority, a.checked_at
    from public.video_availability a
    where a.checked_at <= now() - interval '20 hours'
    order by a.checked_at limit p_limit
  ),
  merged as (
    select distinct on (u.id) u.id, u.priority, u.checked_at
    from (
      select * from suspects union all select * from visible
      union all select * from never union all select * from oldest
    ) u
    order by u.id, u.priority
  )
  select v.id, v.external_id, coalesce(a.miss_count > 0, false)
  from merged m
  join public.videos v on v.id = m.id
  left join public.video_availability a on a.video_id = m.id
  where v.source like 'FANZA%' and v.external_id is not null
  order by m.priority, m.checked_at nulls first
  limit p_limit
$$;

revoke execute on function public.record_video_availability(uuid, boolean, boolean) from public, anon, authenticated;
revoke execute on function public.get_videos_to_check(integer) from public, anon, authenticated;
grant execute on function public.record_video_availability(uuid, boolean, boolean) to service_role;
grant execute on function public.get_videos_to_check(integer) to service_role;

-- 一覧・推薦の関数に「配信終了を除く」条件を足す。
-- リモートに直接適用した変更があり、リポジトリの定義が最新とは限らないため、
-- 関数を書き直さず DB にある現在の定義を置き換える。対象の条件が無ければ適用を失敗させる
do $migration$
declare
  target record;
  fn record;
  definition text;
  patched text;
  hits integer;
begin
  for target in
    select * from (values
      ('get_popular_videos', 'v\.sample_video_url\s+is\s+not\s+null', 'v.delisted_at IS NULL AND v.sample_video_url IS NOT NULL'),
      ('get_videos_by_tags', 'v\.sample_video_url\s+is\s+not\s+null', 'v.delisted_at IS NULL AND v.sample_video_url IS NOT NULL'),
      ('get_videos_feed', 'v\.sample_video_url\s+is\s+not\s+null', 'v.delisted_at IS NULL AND v.sample_video_url IS NOT NULL'),
      ('get_videos_recommendations', 'v\.sample_video_url\s+is\s+not\s+null', 'v.delisted_at IS NULL AND v.sample_video_url IS NOT NULL'),
      ('explore_videos', 'vi\.external_id\s+is\s+not\s+null', 'vi.delisted_at IS NULL AND vi.external_id IS NOT NULL'),
      ('get_related_videos', 'where\s+v\.id\s+<>\s+b\.id', 'where v.id <> b.id and v.delisted_at is null'),
      ('sync_tag_video_order', 'join\s+public\.videos\s+v\s+on\s+v\.id\s*=\s*r\.video_id', 'join public.videos v on v.id = r.video_id and v.delisted_at is null'),
      ('sync_performer_video_order', 'join\s+public\.videos\s+v\s+on\s+v\.id\s*=\s*r\.video_id', 'join public.videos v on v.id = r.video_id and v.delisted_at is null')
    ) as t(name, pattern, replacement)
  loop
    hits := 0;
    for fn in
      select p.oid from pg_proc p where p.pronamespace = 'public'::regnamespace and p.proname = target.name
    loop
      definition := pg_get_functiondef(fn.oid);
      patched := regexp_replace(definition, target.pattern, target.replacement, 'gi');
      if patched <> definition then
        execute patched;
        hits := hits + 1;
      end if;
    end loop;
    if hits = 0 then
      raise exception '配信終了の条件を足せませんでした: %', target.name;
    end if;
  end loop;
end $migration$;

-- 出演者詳細・タグ詳細の並び順テーブルは、配信終了で抜き、復帰で戻す
create function public.sync_video_order_delisted() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  if new.delisted_at is not null then
    with gone as (
      delete from public.tag_video_order where video_id = new.id returning tag_id
    )
    update public.tag_video_totals t set video_count = t.video_count - 1
    from gone g where t.tag_id = g.tag_id;
    delete from public.performer_video_order where video_id = new.id;
  else
    with added as (
      insert into public.tag_video_order (video_id, tag_id, released_at)
      select new.id, vt.tag_id, coalesce(new.product_released_at, '-infinity')
      from public.video_tags vt where vt.video_id = new.id
      on conflict do nothing
      returning tag_id
    )
    insert into public.tag_video_totals as t (tag_id, video_count)
    select tag_id, 1 from added order by tag_id
    on conflict (tag_id) do update set video_count = t.video_count + 1;
    insert into public.performer_video_order (video_id, performer_id, released_at)
    select new.id, vp.performer_id, coalesce(new.product_released_at, '-infinity')
    from public.video_performers vp where vp.video_id = new.id
    on conflict do nothing;
  end if;
  return null;
end $$;

create trigger videos_order_delisted after update of delisted_at on public.videos
  for each row when ((old.delisted_at is null) <> (new.delisted_at is null))
  execute function public.sync_video_order_delisted();
