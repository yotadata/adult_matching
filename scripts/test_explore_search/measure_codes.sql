-- 本番規模の作品に品番の形の ID を振り、品番の検索と表示の速さを測る。最後に戻す
\set ON_ERROR_STOP on
begin;
with n as (select id, row_number() over (order by id) as i from videos)
update videos v set source = 'FANZA', external_id = '1abcd' || lpad(n.i::text, 7, '0') from n where n.id = v.id;
update videos set external_id = '1qqq00001', duration_seconds = 100 where id = (select id from videos order by id limit 1);
update videos set source = 'mgs', external_id = 'mgs_110QQQ-001', maker_code = '110QQQ-001', duration_seconds = 100
 where id = (select id from videos order by id offset 1 limit 1);
analyze videos;
analyze video_identifiers;
select count(*) as videos from videos;
set local role anon;
do $$ begin
  if json_array_length(public.explore_videos(p_query => 'QQQ-001')) is distinct from 2 then raise exception 'NG 品番の検索が当たらない'; end if;
end $$;
set local statement_timeout = '3s';
\timing on
select json_array_length(public.explore_videos(p_query => 'QQQ-001', p_limit => 30)) as hits;
select json_array_length(public.explore_videos(p_query => 'QQQ-001 架空', p_limit => 30)) as hits_two_words;
do $$ begin for i in 1..8 loop perform public.explore_videos(p_query => 'QQQ-001'); end loop; end $$;
select public.video_display_code(id) from public.videos where external_id = 'mgs_110QQQ-001';
rollback;
