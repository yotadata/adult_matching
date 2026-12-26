create role anon; create role authenticated; create role service_role bypassrls;
grant usage on schema public to anon, authenticated, service_role;
create table videos (id uuid primary key, maker text, series text, source text not null, product_released_at timestamptz, delisted_at timestamptz);
create table tags (id uuid primary key, name text not null);
create table performers (id uuid primary key, name text not null);
create table video_tags (video_id uuid, tag_id uuid);
create table video_performers (video_id uuid, performer_id uuid);
create function vid(i int) returns uuid language sql as $$ select ('00000000-0000-4000-8000-' || lpad(i::text, 12, '0'))::uuid $$;
-- 1〜30: 対象。31: 配信終了、32: VR、33: アニメ（どれも数えない）
insert into videos select vid(i), case when i % 2 = 0 then 'Maker A' else 'ＭａｋｅｒＡ' end, case when i <= 20 then 'シリーズ' end,
  'FANZA', timestamptz '2026-01-01' + i * interval '1 day', case when i = 31 then now() end from generate_series(1, 33) i;
update videos set source = 'FANZA_ANIME' where id = vid(33);
insert into tags values (vid(900), 'VR'), (vid(901), 'ジャンル');
insert into video_tags values (vid(32), vid(900)), (vid(1), vid(901));
insert into performers values (vid(800), '出演者');
insert into video_performers values (vid(1), vid(800)), (vid(2), vid(800));
