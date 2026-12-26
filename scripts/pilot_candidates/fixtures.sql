create table videos (id uuid primary key, maker text, series text, source text, thumbnail_url text, product_url text,
  sample_video_url text, product_released_at timestamptz, created_at timestamptz);
create table tags (id int primary key, name text);
create table video_tags (video_id uuid, tag_id int);
create table video_performers (video_id uuid, performer_id int);
insert into videos select ('00000000-0000-4000-8000-' || lpad(i::text, 12, '0'))::uuid, case when i % 2 = 0 then 'Maker A' else 'ＭａｋｅｒＡ' end,
  'シリーズ', 'FANZA', 't', 'p', 's', '2026-06-01', '2026-06-01' from generate_series(1, 30) i;
-- 基準日より後に取り込んだ作品は数えない
insert into videos values ('00000000-0000-4000-8000-000000000999', 'Maker A', 'シリーズ', 'FANZA', 't', 'p', 's', '2026-06-01', '2027-02-01');
