-- Supabase が用意するロール・auth スキーマ・既定の権限の最小限の再現
create extension if not exists vector;
create schema auth;
create table auth.users (
  id uuid primary key,
  email text unique,
  raw_user_meta_data jsonb not null default '{}',
  raw_app_meta_data jsonb not null default '{}',
  created_at timestamptz default now()
);
create function auth.uid() returns uuid language sql stable as
  $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
create role anon;
create role authenticated;
create role service_role bypassrls;
grant usage on schema public, auth to anon, authenticated, service_role;
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
alter default privileges in schema public grant all on sequences to anon, authenticated, service_role;
-- テスト用イメージに pg_cron がないため、予約の呼び出しだけ受け付ける
create schema cron;
create function cron.schedule(text, text, text) returns bigint language sql as 'select 0::bigint';
