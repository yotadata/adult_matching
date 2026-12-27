-- 同じ名前の関数が2つあると、引数名で呼ぶ PostgREST がどちらか決められず失敗する（PGRST203）。
-- 引数を変えるときは、古い関数を正しい引数の型で drop する。
-- search_videos の2つは第1引数の名前が違い、アプリからは呼んでいないので除く
do $$
declare
  duplicated text;
begin
  select string_agg(format('%s(%s)', p.proname, pg_get_function_identity_arguments(p.oid)), E'\n' order by p.proname)
    into duplicated
  from pg_proc p
  where p.pronamespace = 'public'::regnamespace
    and p.proname <> 'search_videos'
    and not exists (select 1 from pg_depend d where d.objid = p.oid and d.deptype = 'e')
    and (select count(*) from pg_proc q
         where q.pronamespace = p.pronamespace and q.proname = p.proname) > 1;
  if duplicated is not null then
    raise exception E'同じ名前の関数が複数あります:\n%', duplicated;
  end if;
end $$;

-- アプリと同じ呼び方（引数名の指定）で実行できること
select count(*) from public.get_popular_videos(user_uuid => null, limit_count => 10, lookback_days => 7);
select count(*) from public.get_videos_recommendations(user_uuid => '00000000-0000-0000-0000-000000000000', page_limit => 10);
select count(*) from public.get_videos_feed(page_limit => 10);
