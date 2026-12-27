-- メーカー・シリーズの一覧に出す代表作。仕様: docs/features/catalog_pages.md
-- 適用しただけでは埋まらない。次の日次ジョブ（JST 4:50）から表示する
alter table public.catalog_stats
  add column cover_video_id uuid references public.videos (id) on delete set null;

-- 代表作は、サムネイルがある発売済みの作品のうち FANZA ランキングが最も上のもの。なければ発売日が新しいもの
create function public.refresh_catalog_covers() returns void
language sql security definer set search_path = '' as $$
  with r as (
    select video_id, min(rank) rank from public.fanza_rankings where video_id is not null group by video_id
  ), c as (
    select distinct on (m.entity_id) m.entity_id, m.video_id
    from public.catalog_video_order m
    join public.videos v on v.id = m.video_id
    left join r on r.video_id = m.video_id
    where coalesce(v.thumbnail_url, '') <> '' and m.released_at <= now()
    order by m.entity_id, r.rank, m.released_at desc, m.video_id desc
  )
  update public.catalog_stats s set cover_video_id = c.video_id
  from c where s.entity_id = c.entity_id and s.cover_video_id is distinct from c.video_id;
$$;
revoke execute on function public.refresh_catalog_covers() from public, anon, authenticated;
grant execute on function public.refresh_catalog_covers() to service_role;

-- 集計（refresh_catalog、JST 4:40）の後に実行する。pg_cron がない環境では登録しない
do $$
begin
  if exists (select 1 from pg_available_extensions where name = 'pg_cron') then
    create extension if not exists pg_cron with schema extensions;
    if exists (select 1 from cron.job where jobname = 'refresh_catalog_covers') then
      perform cron.unschedule('refresh_catalog_covers');
    end if;
    perform cron.schedule('refresh_catalog_covers', '50 19 * * *', 'set statement_timeout = ''5min''; select public.refresh_catalog_covers()');
  end if;
end $$;
