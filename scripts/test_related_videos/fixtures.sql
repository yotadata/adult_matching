-- 関連作品テスト用の最小スキーマと架空データ
create role anon nologin;
create role authenticated nologin;
create role service_role nologin;
create table videos (
  id uuid primary key, external_id text, title text not null, description text,
  thumbnail_url text, image_urls text[], sample_video_url text, source text not null,
  product_url text, affiliate_url text, price numeric, product_released_at timestamptz,
  director text, series text, maker text, label text, maker_code text, duration_seconds int
);
create table tags (id uuid primary key default gen_random_uuid(), name text unique not null);
create table performers (id uuid primary key default gen_random_uuid(), name text not null);
create table video_tags (video_id uuid references videos, tag_id uuid references tags, primary key (video_id, tag_id));
create table video_performers (video_id uuid references videos, performer_id uuid references performers, primary key (video_id, performer_id));
create index on video_tags (tag_id, video_id);
create index on video_performers (performer_id, video_id);

create function vid(n int) returns uuid language sql as $$ select ('00000000-0000-4000-8000-' || lpad(n::text, 12, '0'))::uuid $$;
create function add_video(n int, p_title text, p_series text, p_tags text[], p_performers text[], p_link boolean default true)
returns void language plpgsql as $$
begin
  insert into videos (id, external_id, title, thumbnail_url, source, affiliate_url, series, product_released_at)
  values (vid(n), 'x' || n, p_title, 'https://pics.dmm.co.jp/test/' || n || '.jpg', 'FANZA',
          case when p_link then 'https://al.fanza.co.jp/?af_id=test-990&n=' || n end, p_series,
          timestamptz '2026-01-01' + n * interval '1 day');
  insert into tags (name) select unnest(p_tags) on conflict do nothing;
  insert into video_tags select vid(n), id from tags where name = any(p_tags);
  insert into performers (name) select x from unnest(p_performers) x where not exists (select 1 from performers where name = x);
  insert into video_performers select vid(n), id from performers where name = any(p_performers);
end $$;

select add_video(1, '基準の作品 Part A', 'シリーズS', array['t1','t2','t3','t4','t5','ハイビジョン'], array['P1']);
select add_video(10 + i, 'シリーズ作品 ' || i, 'シリーズS', array['t1'], array[]::text[]) from generate_series(1, 8) i;
select add_video(20, '同じ出演者の作品', null, array['other'], array['P1']);
select add_video(21, '同じ出演者の総集編', null, array['ベスト・総集編'], array['P1']);
select add_video(22, '同じ出演者のVR作品', null, array['VR専用','t1','t2','t3'], array['P1']);
select add_video(23, '基準の作品 Part A', null, array['t1','t2','t3'], array['P1']);
select add_video(24, '基準の作品　Part Ａ', null, array['t1','t2','t3'], array['P1']);
select add_video(25, 'リンクのない作品', null, array['t1','t2','t3'], array['P1'], false);
select add_video(30, '内容が近い作品', null, array['t1','t2','t3','t4'], array[]::text[]);
select add_video(31, '画質タグだけ一致', null, array['ハイビジョン','other'], array[]::text[]);
select add_video(32, 'タグの一致が弱い作品', null, array['t1','other'], array[]::text[]);
select add_video(40, 'オムニバス基準', null, array['t1'], array['P2','P3','P4','P5','P6','P7']);

grant usage on schema public to anon;
grant select on all tables in schema public to anon;

-- 本番にはリポジトリ外で作られた同名のビューがある。マイグレーションはこれに触れずに適用できること
create view tag_video_counts as select tag_id, count(*) as video_count from video_tags group by tag_id;
