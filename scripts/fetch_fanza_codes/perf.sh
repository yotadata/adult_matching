#!/usr/bin/env bash
# 本番に近い件数の使い捨て DB で、2 つの関数の時間と計画を見る。対象の取得は手元では直す前も速いので、
# 効果は計画（発売日の索引をたどる）で確かめる
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh
DB="fc-perf-$WT_ID"
trap 'docker rm -f -v "$DB" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$DB" --network none -e POSTGRES_PASSWORD=test postgres:17 >/dev/null
until docker exec "$DB" pg_isready -q -h 127.0.0.1 -U postgres; do sleep 1; done
{
  cat <<'SQL'
create role anon; create role authenticated; create role service_role;
create table public.videos (id uuid primary key default gen_random_uuid(), source text not null, external_id text not null,
  maker_code text, delisted_at timestamptz, product_released_at timestamptz, created_at timestamptz default now(), filler text);
create table public.tags (id uuid primary key default gen_random_uuid(), name text not null);
create table public.video_tags (video_id uuid references public.videos(id), tag_id uuid references public.tags(id), primary key (video_id, tag_id));
-- 1 行を本番と同じくらいの大きさにする
insert into public.videos (source, external_id, maker_code, product_released_at, created_at, filler)
  select case when g % 4 = 0 then 'mgs' else 'FANZA' end, 'x' || g, 'x' || g, now() - g * interval '1 hour', now() - g * interval '10 minutes', repeat('a', 1200)
  from generate_series(1, 240000) g;
SQL
  cat supabase/migrations/20261231230000_add_video_identifiers.sql supabase/migrations/20261231240000_add_identifier_fetch.sql \
    supabase/migrations/20261231250000_speed_up_identifier_fetch.sql supabase/migrations/20261231260000_fetch_targets_stop_early.sql
  cat <<'SQL'
analyze;
set statement_timeout = '8s';
\timing on
\echo 配信品番の追加（表が空）
select add_delivery_identifiers();
\echo 配信品番の追加（2 回目）
select add_delivery_identifiers();
\echo 対象の取得（1000 件）
select count(*) from fanza_code_fetch_targets(1000);
\echo 対象の取得の計画
load 'auto_explain';
set auto_explain.log_min_duration = 0;
set auto_explain.log_nested_statements = on;
set auto_explain.log_level = notice;
set client_min_messages = notice;
select count(*) from fanza_code_fetch_targets(5);
SQL
} | docker exec -i "$DB" psql -X -q -t -A -v ON_ERROR_STOP=1 -U postgres 2>&1
