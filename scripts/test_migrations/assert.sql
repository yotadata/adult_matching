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

-- 類似作品検索がベクトルのインデックスを使い、除外で件数が欠けないこと
insert into videos (id, title, source, external_id, sample_video_url)
select gen_random_uuid(), 'v' || i, 'FANZA', 'rec' || i, 'https://example.test/s.mp4' from generate_series(1, 3000) i;
insert into video_embeddings (video_id, embedding, model_version)
select v.id, l2_normalize((select array_agg(random() - 0.5 + i * 0) from generate_series(1, 128) i)::vector)::halfvec(128), 'test'
from videos v cross join lateral (select v.external_id) x(i) where v.external_id like 'rec%';
insert into auth.users (id) values ('00000000-0000-0000-0000-000000000001');
insert into user_video_decisions (user_id, video_id, decision_type)
select '00000000-0000-0000-0000-000000000001', id, 'swipe_like' from videos where external_id like 'rec%' limit 200;
analyze;
do $$
declare
  n int;
begin
  set local enable_seqscan = off;
  -- plpgsql は6回目以降に汎用の実行計画へ切り替えることがあるので、繰り返して確かめる
  for i in 1..10 loop
    select count(*) into n from public.get_videos_recommendations(
      user_uuid => '00000000-0000-0000-0000-000000000001', page_limit => 100);
  end loop;
  if n <> 100 then
    raise exception '類似作品が100件返りません: %件', n;
  end if;
  if pg_stat_get_xact_numscans('video_embeddings_hnsw_cosine_idx'::regclass) < 10 then
    raise exception '類似作品検索がインデックスを使っていません';
  end if;
end $$;
