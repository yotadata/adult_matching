-- 架空データ。テーブル定義は本番の該当列と索引だけを再現する
create role anon nologin; create role authenticated nologin; create role service_role nologin;
grant usage on schema public to anon, authenticated, service_role;

create table videos (id uuid primary key, title text not null, thumbnail_url text, image_urls text[], source text not null default 'FANZA', product_released_at timestamptz);
create table tags (id uuid primary key, name text not null);
create table performers (id uuid primary key, name text not null, merged_into uuid, ruby text);
create table video_tags (video_id uuid references videos on delete cascade, tag_id uuid references tags on delete cascade, primary key (video_id, tag_id));
create index on video_tags (tag_id, video_id);
create table video_performers (video_id uuid references videos on delete cascade, performer_id uuid references performers on delete cascade, primary key (video_id, performer_id));
grant select on videos, tags, performers, video_tags, video_performers to anon;

create function vid(n int) returns uuid language sql immutable as $$ select ('00000000-0000-4000-8000-' || lpad(n::text, 12, '0'))::uuid $$;

-- 100 作品。番号が大きいほど新しい
insert into videos (id, title, product_released_at)
  select vid(n), '作品 ' || n, timestamptz '2025-01-01' + n * interval '1 day' from generate_series(1, 100) n;
insert into tags values ('10000000-0000-4000-8000-000000000001', '多いタグ'), ('10000000-0000-4000-8000-000000000002', '少ないタグ'), ('10000000-0000-4000-8000-000000000003', '空タグ');
insert into performers values ('20000000-0000-4000-8000-000000000001', 'テスト女優');
insert into performers values ('20000000-0000-4000-8000-000000000002', '出演作なし');
insert into performers values ('20000000-0000-4000-8000-000000000003', '統合された人', '20000000-0000-4000-8000-000000000001');
insert into video_tags select vid(n), '10000000-0000-4000-8000-000000000001' from generate_series(1, 60) n;
insert into video_tags select vid(n), '10000000-0000-4000-8000-000000000002' from generate_series(1, 3) n;
insert into video_performers select vid(n), '20000000-0000-4000-8000-000000000001' from generate_series(1, 30) n;
