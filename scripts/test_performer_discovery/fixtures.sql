-- 女優ページの回遊枠テスト用の最小スキーマと架空データ
create role anon nologin;
create role authenticated nologin;
create role service_role nologin;
create table videos (
  id uuid primary key, external_id text, title text not null, description text,
  thumbnail_url text, image_urls text[], sample_video_url text, source text not null,
  product_url text, affiliate_url text, price numeric, product_released_at timestamptz,
  director text, series text, maker text, label text
);
create table tags (id uuid primary key default gen_random_uuid(), name text unique not null);
create table performers (id uuid primary key, name text not null, fanza_actress_id text, merged_into uuid, ruby text);
create table video_tags (video_id uuid references videos, tag_id uuid references tags, primary key (video_id, tag_id));
create table video_performers (video_id uuid references videos, performer_id uuid references performers, primary key (video_id, performer_id));
create index on video_tags (tag_id, video_id);
create table performer_video_order (video_id uuid, performer_id uuid, released_at timestamptz, primary key (video_id, performer_id));
create index on performer_video_order (performer_id, released_at, video_id);
create table tag_video_order (video_id uuid, tag_id uuid, released_at timestamptz, primary key (video_id, tag_id));
create index on tag_video_order (tag_id, released_at, video_id);
create table related_tag_video_counts (tag_id uuid primary key, video_count bigint);

create function vid(n int) returns uuid language sql as $$ select ('00000000-0000-4000-8000-' || lpad(n::text, 12, '0'))::uuid $$;
create function pid(n int) returns uuid language sql as $$ select ('00000000-0000-4000-9000-' || lpad(n::text, 12, '0'))::uuid $$;
insert into performers values
  (pid(1), '基準の女優', '1'), (pid(2), '共演の女優', '2'), (pid(3), '近い女優', '3'),
  (pid(4), '非表示の出演者', null), (pid(5), '遠い女優', '5'), (pid(6), '作品のない女優', '6');

create function add_video(n int, p_title text, p_tags text[], p_performers int[], p_link boolean default true)
returns void language plpgsql as $$
begin
  insert into videos (id, external_id, title, thumbnail_url, source, affiliate_url, product_released_at)
  values (vid(n), 'x' || n, p_title, 'https://pics.dmm.co.jp/test/' || n || '.jpg', 'FANZA',
          case when p_link then 'https://al.fanza.co.jp/?af_id=test-990&n=' || n end,
          timestamptz '2025-01-01' + n * interval '40 days');
  insert into tags (name) select unnest(p_tags) on conflict do nothing;
  insert into video_tags select vid(n), id from tags where name = any(p_tags);
  insert into video_performers select vid(n), pid(x) from unnest(p_performers) x;
  insert into performer_video_order select vid(n), pid(x), timestamptz '2025-01-01' + n * interval '40 days' from unnest(p_performers) x;
  insert into tag_video_order select vid(n), id, timestamptz '2025-01-01' + n * interval '40 days' from tags where name = any(p_tags);
end $$;

select add_video(1, '基準の出演作', array['ジャンルA','ジャンルB','ハイビジョン'], array[1]);
select add_video(2, '共演した作品', array['ジャンルA','ジャンルC'], array[1,2,4]);
select add_video(10, '近い女優の作品1', array['ジャンルA','ジャンルB'], array[3]);
select add_video(11, '近い女優の作品2', array['ジャンルA','ジャンルB'], array[3]);
select add_video(12, '出演者のない近い作品', array['ジャンルA','ジャンルB'], array[]::int[]);
select add_video(13, '近いVR作品', array['ジャンルA','ジャンルB','VR専用'], array[5]);
select add_video(14, '近い総集編', array['ジャンルA','ジャンルB','ベスト・総集編'], array[5]);
select add_video(15, 'リンクのない作品', array['ジャンルA','ジャンルB'], array[5], false);
select add_video(16, '一致が1つだけの作品', array['ジャンルA','別ジャンル'], array[5]);

grant usage on schema public to anon;
grant select on all tables in schema public to anon;
update performers set ruby = 'きじゅんじょゆう' where id = pid(1);
