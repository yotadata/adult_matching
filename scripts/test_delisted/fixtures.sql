-- scripts/test_related_videos/fixtures.sql の後に流す。配信終了の確認に必要な列と表を足す
create extension if not exists vector;
create schema auth;
create function auth.uid() returns uuid language sql as $$ select null::uuid $$;
alter table videos add column thumbnail_vertical_url text, add column preview_video_url text,
  add column has_performer boolean default true, add column distribution_code text;
create table tag_groups (id uuid primary key default gen_random_uuid(), name text, show_in_ui boolean);
alter table tags add column tag_group_id uuid references tag_groups;
create table user_video_decisions (user_id uuid, video_id uuid, decision_type text, created_at timestamptz default now());
create table user_excluded_tags (user_id uuid, tag_id uuid);
create table user_embeddings (user_id uuid, embedding halfvec(128));
create table video_embeddings (video_id uuid, embedding halfvec(128), model_version text, updated_at timestamptz default now());
create table video_popularity_daily (video_id uuid, d date, likes int);
create table fanza_rankings (video_id uuid, rank int);
create table public_list_videos (video_id uuid);
create table user_profiles (user_id uuid primary key);
