create role anon; create role authenticated; create role service_role bypassrls;
grant usage on schema public to anon, authenticated, service_role;
create table videos (id uuid primary key, maker text, series text, source text not null, product_released_at timestamptz,
  delisted_at timestamptz, thumbnail_url text default 't', product_url text default 'p', sample_video_url text default 's');
create table tags (id uuid primary key, name text not null);
create table fanza_rankings (video_id uuid, rank int not null);
create table performers (id uuid primary key, name text not null, fanza_actress_id text);
create table video_tags (video_id uuid, tag_id uuid);
create table video_performers (video_id uuid, performer_id uuid);
create function vid(i int) returns uuid language sql as $$ select ('00000000-0000-4000-8000-' || lpad(i::text, 12, '0'))::uuid $$;
create function add_videos(first int, n int, maker text, series text, series_n int) returns void language sql as $$
  insert into videos (id, maker, series, source, product_released_at)
  select vid(first + i), maker, case when i < series_n then series end, 'FANZA', now() - (i + 1) * interval '1 day'
  from generate_series(0, n - 1) i
$$;
-- Maker A は表記が 2 通りで 30 作品（シリーズは 20）。31: 配信終了、32: VR、33: アニメ（どれも数えない）
select add_videos(1, 33, 'Maker A', 'シリーズ', 20);
update videos set maker = 'ＭａｋｅｒＡ' where id in (select vid(i) from generate_series(1, 33, 2) i);
update videos set delisted_at = now() where id = vid(31);
update videos set source = 'FANZA_ANIME' where id = vid(33);
-- 作品数の下限（10）の前後。Maker B は 9 作品、Maker D は 10 作品
select add_videos(101, 9, 'Maker B', null, 0);
select add_videos(301, 10, 'Maker D', null, 0);
-- メーカーの 84% を占めるシリーズ
select add_videos(201, 25, 'Maker C', 'ほぼ全部', 21);
insert into tags values (vid(900), 'VR'), (vid(901), 'ジャンル');
insert into video_tags values (vid(32), vid(900)), (vid(1), vid(901));
insert into performers values (vid(800), '出演者', '1'), (vid(801), '女優でない', null);
insert into video_performers values (vid(1), vid(800)), (vid(2), vid(800)), (vid(1), vid(801));
