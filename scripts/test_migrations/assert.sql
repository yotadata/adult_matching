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

-- 除外タグを付けた作品が、類似作品・人気・タグ指定のどの枠にも出ないこと
-- この使い捨て DB だけ、auth.uid() がログイン中の利用者を返すようにする
create or replace function auth.uid() returns uuid language sql stable as
$$ select current_setting('request.jwt.claim.sub', true)::uuid $$;
do $$
declare
  uid constant uuid := '00000000-0000-0000-0000-000000000001';
  banned uuid := gen_random_uuid();
  wanted uuid := gen_random_uuid();
  banned_videos uuid[];
  n int;
begin
  perform set_config('request.jwt.claim.sub', uid::text, true);
  insert into tags (id, name) values (banned, 'test-banned'), (wanted, 'test-wanted');
  update videos set has_performer = true where external_id like 'rec%';
  insert into video_tags (video_id, tag_id)
  select id, wanted from videos where external_id like 'rec%';
  -- 2件に1件を除外対象にする
  select array_agg(id) into banned_videos from videos
  where external_id like 'rec%' and substr(external_id, 4)::int % 2 = 0;
  insert into video_tags (video_id, tag_id) select unnest(banned_videos), banned;
  insert into auth.users (id) values ('00000000-0000-0000-0000-000000000002');
  insert into user_video_decisions (user_id, video_id, decision_type)
  select '00000000-0000-0000-0000-000000000002', id, 'swipe_like' from videos where external_id like 'rec%';
  refresh materialized view video_popularity_daily;
  -- 人気枠はランキングから出る。番号の小さい順に順位を付ける
  insert into fanza_rankings (source, rank, video_id, external_id)
  select 'test', substr(external_id, 4)::int, id, external_id from videos
  where external_id like 'rec%' and substr(external_id, 4)::int <= 500;
  insert into user_excluded_tags (user_id, tag_id) values (uid, banned);

  select count(*) into n from get_videos_recommendations(user_uuid => uid, page_limit => 100) f
  where f.id = any(banned_videos);
  if n > 0 then raise exception '類似作品に除外タグの作品が出ます: %件', n; end if;
  select count(*) into n from get_videos_recommendations(user_uuid => uid, page_limit => 100);
  if n <> 100 then raise exception '除外タグがあると類似作品が100件返りません: %件', n; end if;

  select count(*) into n from get_popular_videos(user_uuid => uid, limit_count => 100) f
  where f.id = any(banned_videos);
  if n > 0 then raise exception '人気作品に除外タグの作品が出ます: %件', n; end if;
  select count(*) into n from get_popular_videos(user_uuid => uid, limit_count => 100);
  if n <> 100 then raise exception '除外タグがあると人気作品が100件返りません: %件', n; end if;

  select count(*) into n from get_videos_by_tags(tag_ids => array[wanted], exclude_ids => '{}'::uuid[], p_limit => 100) f
  where f.id = any(banned_videos);
  if n > 0 then raise exception 'タグ指定の枠に除外タグの作品が出ます: %件', n; end if;
  select count(*) into n from get_videos_by_tags(tag_ids => array[wanted], exclude_ids => '{}'::uuid[], p_limit => 100);
  if n <> 100 then raise exception '除外タグがあるとタグ指定の枠が100件返りません: %件', n; end if;
end $$;

-- 人気枠はランキング上位100件からの抽選で、いいねは使わないこと
do $$
declare
  liked_only uuid;
  first_ids uuid[];
  second_ids uuid[];
  n int;
begin
  -- いいねはあるがランキングに無い作品
  select v.id into liked_only from videos v
  join video_popularity_daily p on p.video_id = v.id
  where v.has_performer and not exists (select 1 from fanza_rankings r where r.video_id = v.id)
  limit 1;
  if liked_only is null then raise exception 'テストの前提が崩れています'; end if;

  select array_agg(id) into first_ids from get_popular_videos(limit_count => 30);
  select array_agg(id) into second_ids from get_popular_videos(limit_count => 30);
  if array_length(first_ids, 1) <> 30 then raise exception '人気作品が30件返りません'; end if;
  if first_ids = second_ids then raise exception '人気作品が毎回同じ並びです'; end if;

  select count(*) into n from unnest(first_ids || second_ids) i
  where not exists (select 1 from fanza_rankings r where r.video_id = i and r.rank <= 100);
  if n > 0 then raise exception 'ランキング上位100件の外の作品が出ます: %件', n; end if;
  if liked_only = any(first_ids || second_ids) then raise exception 'いいねだけの作品が出ます'; end if;
end $$;

-- 作品を取り込むと、番号の表に配信品番（MGS は販売店の品番も）が入ること
do $$
declare
  fanza uuid;
  mgs uuid;
  got text;
begin
  insert into videos (source, external_id, maker_code, title) values ('FANZA', 'idt00001', 'idt00001', 't') returning id into fanza;
  insert into videos (source, external_id, maker_code, title) values ('mgs', 'mgs_300IDT-001', '300IDT-001', 't') returning id into mgs;
  update videos set maker_code = '300IDT-001' where id = mgs;
  select string_agg(id_type || ':' || value || ':' || source, ',' order by value collate "C", id_type) into got
  from video_identifiers where video_id in (fanza, mgs);
  if got is distinct from 'delivery:300IDT-001:mgs,retailer:300IDT-001:mgs,delivery:idt00001:fanza_api' then
    raise exception '番号が足されません: %', got;
  end if;
  update videos set maker_code = '300IDT-002' where id = mgs;
  if not exists (select 1 from video_identifiers where video_id = mgs and value = '300IDT-002') then
    raise exception '変わった品番が足されません';
  end if;
  delete from videos where id in (fanza, mgs);
end $$;

-- 作品ページの取得のためのものが残っていないこと
do $$
begin
  if to_regclass('public.video_identifier_checks') is not null or to_regprocedure('public.fanza_code_fetch_targets(int)') is not null
    or to_regprocedure('public.add_delivery_identifiers()') is not null or to_regclass('public.videos_fanza_code_targets_idx') is not null
    or to_regclass('public.videos_created_at_idx') is not null then
    raise exception '取得のためのものが残っています';
  end if;
end $$;

-- 公開ロールはメーカー品番だけを読めて、書けないこと。推定の品番の表は残っていないこと
do $$
declare
  v uuid;
  got text;
begin
  if to_regclass('public.video_product_codes') is not null then raise exception '推定の品番の表が残っています'; end if;
  insert into videos (source, external_id, title) values ('FANZA', 'pub00001', 't') returning id into v;
  insert into video_identifiers (video_id, id_type, value, edition, source) values (v, 'maker', 'PUB001', 'DVD', 'maker_official');
  set local role anon;
  select string_agg(id_type || ':' || value, ',') into got from video_identifiers where video_id = v;
  if got is distinct from 'maker:PUB001' then raise exception '公開ロールに見える番号が違います: %', got; end if;
  begin
    insert into video_identifiers (video_id, id_type, value, source) values (v, 'maker', 'X1', 'mgs');
    raise exception '公開ロールが書けます';
  exception when insufficient_privilege then null;
  end;
  reset role;
  delete from videos where id = v;
end $$;
