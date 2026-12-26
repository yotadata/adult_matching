create table public.videos (id serial primary key, external_id text, title text, source text not null, product_released_at timestamptz,
  thumbnail_url text, affiliate_url text, product_url text, price numeric, image_urls text[], sample_video_url text, duration_seconds int,
  has_performer boolean not null default false, created_at timestamptz not null default now());
create table public.video_performers (video_id int, performer_id int);
create table public.video_tags (video_id int, tag_id int);
create table public.tag_video_order (video_id int, tag_id int);
create table public.performer_video_order (video_id int, performer_id int);
create table public.tag_video_totals (tag_id int, video_count bigint);
create table public.video_embeddings (video_id int);
create table public.fanza_rankings (source text, rank int, video_id int);
