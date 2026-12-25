-- 書けてはいけない操作は「権限エラー」か「0 件」になることを確認する
create function pg_temp.blocked(stmt text) returns void language plpgsql as $$
declare n bigint;
begin
  execute stmt;
  get diagnostics n = row_count;
  if n > 0 then raise exception '書き込めてしまった: %', stmt; end if;
exception when insufficient_privilege then null;
end $$;

do $$
declare r text; s text;
begin
  foreach r in array array['anon', 'authenticated'] loop
    execute format('set local role %I', r);
    perform set_config('request.jwt.claim.sub',
      case r when 'authenticated' then 'a0000000-0000-4000-8000-000000000002' else '' end, true);
    foreach s in array array[
      $q$insert into videos (external_id, title, source) values ('evil', 'evil', 'FANZA')$q$,
      $q$update videos set title = 'evil'$q$,
      $q$delete from videos$q$,
      $q$insert into video_tags values ('b0000000-0000-4000-8000-000000000001', 'c0000000-0000-4000-8000-000000000001')$q$,
      $q$insert into video_performers values ('b0000000-0000-4000-8000-000000000001', 'd0000000-0000-4000-8000-000000000001')$q$,
      $q$insert into tags (name) values ('evil')$q$,
      $q$insert into performers (name) values ('evil')$q$,
      $q$insert into list_likes (list_id, fingerprint) select id, 'evil' from public_lists$q$,
      $q$delete from list_likes$q$,
      -- 他人になりすました判定
      $q$insert into user_video_decisions (user_id, video_id, decision_type) values ('a0000000-0000-4000-8000-000000000001', 'b0000000-0000-4000-8000-000000000001', 'swipe_nope')$q$
    ] loop
      perform pg_temp.blocked(s);
    end loop;
    reset role;
  end loop;
end $$;

-- 正当な操作は通る
begin;
set local role authenticated;
set local request.jwt.claim.sub = 'a0000000-0000-4000-8000-000000000002';
-- ゲスト判定の引き継ぎと同じ upsert
insert into user_video_decisions (user_id, video_id, decision_type)
  values ('a0000000-0000-4000-8000-000000000002', 'b0000000-0000-4000-8000-000000000001', 'swipe_like')
  on conflict (user_id, video_id) do update set decision_type = excluded.decision_type;
commit;

begin;
set local role anon;
do $$ begin
  if not (toggle_list_like('tok', 'guest') ->> 'liked')::boolean then raise exception 'いいねを付けられない'; end if;
  if (toggle_list_like('tok', 'guest') ->> 'liked')::boolean then raise exception 'いいねを外せない'; end if;
  if (select count(*) from videos) <> 1 or (select count(*) from list_likes) <> 1 then raise exception '読み取りが壊れた'; end if;
end $$;
commit;

-- 取り込み（service_role）は書け、出演者一覧のトリガーも動く
begin;
set local role service_role;
insert into videos (id, external_id, title, source) values ('b0000000-0000-4000-8000-000000000002', 'v2', 'v2', 'FANZA');
update videos set title = 'v2b' where external_id = 'v2';
insert into video_tags values ('b0000000-0000-4000-8000-000000000002', 'c0000000-0000-4000-8000-000000000001');
insert into video_performers values ('b0000000-0000-4000-8000-000000000002', 'd0000000-0000-4000-8000-000000000001');
commit;

do $$ begin
  if (select count(*) from performer_video_order) <> 1 then raise exception 'トリガーが動いていない'; end if;
end $$;
