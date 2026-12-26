-- 架空の構成。テーブル定義は本番の該当列だけを再現する
create role anon nologin; create role authenticated nologin; create role service_role nologin bypassrls;
grant usage on schema public to anon, authenticated, service_role;
create table performers (id uuid primary key default gen_random_uuid(), name text not null, fanza_actress_id text unique);
create table video_performers (video_id uuid, performer_id uuid references performers, primary key (video_id, performer_id));
grant select, update on performers to service_role;

-- 読みは後から API（モック）で入れる
insert into performers (name, fanza_actress_id) values
  ('@YOU', '1'), ('吉高寧々', '2'), ('あいだ飛鳥', '3'), ('河北彩花', '4'), ('JULIA', '5'),
  ('＠読み不明', '6'), ('AIKA', '7'), ('漢字不明子', '8'), ('ガッキー', '9'), ('渡辺まお', '10'), ('非表示の素人', null), ('出演作なし', '11');
insert into performers (name, fanza_actress_id) select '佐藤' || n, (100 + n)::text from generate_series(1, 70) n;
insert into video_performers select gen_random_uuid(), id from performers where name <> '出演作なし';
create materialized view listed_performers as select id, name from performers where fanza_actress_id is not null;
grant select on listed_performers to anon;
