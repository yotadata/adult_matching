-- 使い捨て DB 用の合成 videos 表(列と制約は supabase/migrations の定義に合わせる)
create table public.videos (
  id uuid primary key default gen_random_uuid(),
  external_id text unique,
  title text not null,
  description text,
  duration_seconds int,
  thumbnail_url text,
  thumbnail_vertical_url text,
  preview_video_url text,
  distribution_code text,
  maker_code text,
  director text,
  series text,
  maker text,
  label text,
  price numeric,
  distribution_started_at timestamptz,
  product_released_at timestamptz,
  sample_video_url text,
  image_urls text[],
  source text not null,
  published_at timestamptz default now(),
  product_url text,
  affiliate_url text,
  created_at timestamptz default now(),
  has_performer boolean not null default false,
  unique (source, distribution_code, maker_code)
);

create table public.tag_groups (id uuid primary key default gen_random_uuid(), name text unique not null);
create table public.tags (id uuid primary key default gen_random_uuid(), name text unique not null, tag_group_id uuid references public.tag_groups(id));
create table public.performers (id uuid primary key default gen_random_uuid(), name text unique not null, ruby text, fanza_actress_id text unique);
create table public.video_tags (video_id uuid references public.videos(id) on delete cascade, tag_id uuid references public.tags(id), primary key (video_id, tag_id));
create table public.video_performers (video_id uuid references public.videos(id) on delete cascade, performer_id uuid references public.performers(id), primary key (video_id, performer_id));
create table public.fanza_rankings (source text not null, rank int not null, video_id uuid, external_id text not null, updated_at timestamptz not null default now(), primary key (source, rank));
