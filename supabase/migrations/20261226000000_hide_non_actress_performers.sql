-- MGS の出演欄には「大学生」「20歳」など女優名でない文字列が多い（docs/features/performer_visibility.md）。
-- 表示するのは FANZA の女優 ID がある行だけにする。データは消さないので、元の定義に戻せば再表示できる。

-- 1. 読み取り権限。PostgREST の直接読み取り・埋め込み・SECURITY INVOKER の関数はこれだけで隠れる
do $$
declare p record;
begin
  for p in select policyname from pg_policies
    where schemaname = 'public' and tablename = 'performers' and cmd in ('SELECT', 'ALL')
  loop
    execute format('drop policy %I on public.performers', p.policyname);
  end loop;
end $$;
alter table public.performers enable row level security;
create policy "read listed performers" on public.performers
  for select using (fanza_actress_id is not null);

-- 2. 一覧・検索候補・サイトマップ用。出演作の有無はその場で調べると未キャッシュで 3 秒近くかかるため日次で集計する
create materialized view public.listed_performers as
  select p.id, p.name
  from public.performers p
  where p.fanza_actress_id is not null
    and exists (select 1 from public.video_performers vp where vp.performer_id = p.id);
create unique index listed_performers_id_idx on public.listed_performers (id);
create index listed_performers_name_idx on public.listed_performers (name, id);
grant select on public.listed_performers to anon, authenticated, service_role;

create extension if not exists pg_cron;
-- 取り込み（JST 08:13）の後に更新する
select cron.schedule('refresh_listed_performers', '30 23 * * *',
  'refresh materialized view concurrently public.listed_performers');

-- 3. SECURITY DEFINER の関数は読み取り権限を通らないため、結合条件を足す。
--    本番の定義がリポジトリと異なっていても壊さないよう、現在の定義を書き換える
do $$
declare
  f record;
  def text;
  new_def text;
begin
  for f in
    select p.oid, p.proname, p.prosrc from pg_proc p
    where p.pronamespace = 'public'::regnamespace
      and ((p.prosecdef and p.prosrc ~* '\mperformers\M') or p.proname = 'get_related_videos')
  loop
    def := pg_get_functiondef(f.oid);
    -- 作品に紐づく出演者の結合
    new_def := regexp_replace(def,
      '(join\s+public\.performers\s+(\w+)\s+on\s+\2\.id\s*=\s*\w+\.performer_id)',
      '\1 and \2.fanza_actress_id is not null', 'gi');
    -- 検索候補
    new_def := regexp_replace(new_def,
      'from\s+public\.performers(\s+where\s+name\s+ilike)',
      'FROM public.listed_performers\1', 'gi');
    -- 関連作品の「同じ出演者」
    new_def := regexp_replace(new_def,
      'from\s+video_performers\s+vp\s+where\s+vp\.video_id\s*=\s*p_video_id',
      'from video_performers vp join performers pf on pf.id = vp.performer_id and pf.fanza_actress_id is not null where vp.video_id = p_video_id',
      'gi');
    if new_def = def then
      raise exception '出演者の条件を追加できない関数があります: %', f.proname;
    end if;
    execute new_def;
  end loop;
end $$;
