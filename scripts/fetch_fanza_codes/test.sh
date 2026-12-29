#!/usr/bin/env bash
# 外部には接続しない。取得の動きは見本のページで、DB は使い捨ての Postgres と PostgREST で確かめる
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh
NET="fc-net-$WT_ID"; DB="fc-db-$WT_ID"; REST="fc-rest-$WT_ID"; IMG="fetch-fanza-codes-test:$WT_ID"
cleanup() { docker rm -f -v "$DB" "$REST" >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; docker rmi "$IMG" >/dev/null 2>&1 || true; }
trap cleanup EXIT
docker build -q -t "$IMG" scripts/fetch_fanza_codes >/dev/null
docker run --rm --init --network none --name "fc-unit-$WT_ID" "$IMG" node --test daily.test.mjs

docker network create --internal "$NET" >/dev/null
docker run -d --name "$DB" --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test postgres:17 >/dev/null
until docker exec "$DB" pg_isready -q -h 127.0.0.1 -U postgres; do sleep 1; done
q() { docker exec -i "$DB" psql -X -q -t -A -F' ' -v ON_ERROR_STOP=1 -U postgres "$@"; }
q <<'SQL'
create role anon; create role authenticated; create role service_role bypassrls;
grant usage on schema public to anon, authenticated, service_role;
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
create table public.videos (id uuid primary key default gen_random_uuid(), source text not null, external_id text not null,
  maker_code text, delisted_at timestamptz, product_released_at timestamptz, created_at timestamptz default now());
create table public.tags (id uuid primary key default gen_random_uuid(), name text not null);
create table public.video_tags (video_id uuid references public.videos(id) on delete cascade, tag_id uuid references public.tags(id), primary key (video_id, tag_id));
grant select on public.videos, public.tags, public.video_tags to service_role;
SQL
q < supabase/migrations/20261231230000_add_video_identifiers.sql
q < supabase/migrations/20261231240000_add_identifier_fetch.sql
q < supabase/migrations/20261231250000_speed_up_identifier_fetch.sql
q < supabase/migrations/20261231260000_fetch_targets_stop_early.sql
q <<'SQL'
insert into public.videos (source, external_id, maker_code, delisted_at, product_released_at) values
 ('FANZA', 'old001', 'old001', null, '2020-01-01'), ('FANZA', 'new001', 'new001', null, '2026-01-01'),
 ('FANZA', 'retry001', 'retry001', null, '2023-01-01'), ('FANZA', 'gone001', 'gone001', now(), '2027-01-01'),
 ('FANZA', 'vr001', 'vr001', null, '2027-01-01'),
 ('mgs', 'mgs_ABC-1', '300ABC-1', null, null),
 ('FANZA', 'soon001', 'soon001', null, now() - interval '8 days'), ('FANZA', 'wait001', 'wait001', null, '2022-01-01'),
 ('FANZA', 'thrice001', 'thrice001', null, '2022-01-01'), ('FANZA', 'nofield001', 'nofield001', null, '2022-01-01');
insert into public.video_identifier_checks (video_id, status, attempts, checked_at)
  select v.id, x.status, x.attempts, now() - x.age from public.videos v join (values
    ('soon001', 'no_field', 1, interval '8 days'), ('wait001', 'error', 1, interval '1 day'),
    ('thrice001', 'error', 3, interval '8 days'), ('nofield001', 'no_field', 1, interval '8 days')
  ) x(external_id, status, attempts, age) using (external_id);
insert into public.videos (source, external_id, delisted_at, created_at) values ('FANZA', 'longago001', now(), now() - interval '30 days');
insert into public.tags (name) values ('VR');
insert into public.video_tags select v.id, t.id from public.videos v, public.tags t where v.external_id = 'vr001';
insert into public.video_identifier_checks (video_id, status, attempts, checked_at)
  select id, 'error', 1, now() - interval '8 days' from public.videos where external_id = 'retry001';
SQL
eq() { [ "$1" = "$2" ] || { echo "失敗: $3（期待 $2、実際 $1）"; exit 1; }; echo "ok: $3"; }
eq "$(q -c "select has_table_privilege('anon','video_identifier_checks','select'), has_function_privilege('anon','add_delivery_identifiers()','execute'), has_function_privilege('authenticated','fanza_code_fetch_targets(int)','execute'), has_function_privilege('service_role','fanza_code_fetch_targets(int)','execute')")" "f f f t" "公開ロールは読めず、実行できない"

q <<'SQL'
create role authenticator login noinherit password 'test';
grant service_role to authenticator;
alter role authenticator set statement_timeout = '1s';
create function public.slow_with_limit() returns int language sql set statement_timeout = '10s' as 'select 1 from pg_sleep(2)';
create function public.slow_without_limit() returns int language sql as 'select 1 from pg_sleep(2)';
SQL

docker run -d --name "$REST" --network "$NET" --network-alias rest \
  -e PGRST_DB_URI=postgres://authenticator:test@db:5432/postgres -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=service_role \
  postgrest/postgrest:v13.0.7 >/dev/null
docker run --rm --init --network "$NET" --name "fc-api-$WT_ID" -e REST_URL=http://rest:3000 "$IMG" \
  sh -c 'for i in $(seq 60); do node -e "fetch(process.env.REST_URL).then(r=>process.exit(r.ok?0:1),()=>process.exit(1))" && break; sleep 1; done; node api.check.mjs'
eq "$(q -c "select value, count(*) from video_identifiers where source='fanza_page' group by 1")" "NEW-001 1" "同じ値は 2 回保存しても 1 行"
eq "$(q -c "select value, source from video_identifiers where id_type='retailer'")" "300ABC-1 mgs" "MGS の販売店の品番も足す"
# 今日すでに 1,000 件見ていたら、対象を返さない
q -c "insert into public.videos (source, external_id) select 'FANZA', 'fill' || g from generate_series(1, 1000) g;
  insert into public.video_identifier_checks (video_id, status) select id, 'ok' from public.videos where external_id like 'fill%'"
eq "$(q -c 'select count(*) from fanza_code_fetch_targets(1000)')" 0 "1 日の合計は 1,000 件まで"
eq "$(q -c "select count(*) from video_identifiers i join videos v on v.id = i.video_id where v.external_id = 'longago001'")" 0 "14 日より前に取り込んだ作品は足さない"
# 本物の 2 関数に制限時間があること
eq "$(q -c "select count(*) from pg_proc where proname in ('fanza_code_fetch_targets','add_delivery_identifiers') and 'statement_timeout=120s' = any(proconfig)")" 2 "2 つの関数に制限時間がある"
# 件数がそろった所で止まる計画（索引をたどり、並べ替えがない）
plan="$(q <<'SQL' 2>&1
delete from public.video_identifier_checks;
insert into public.videos (source, external_id, product_released_at) select 'FANZA', 'plan' || g, now() - g * interval '1 hour' from generate_series(1, 20000) g;
analyze;
load 'auto_explain';
set auto_explain.log_min_duration = 0;
set auto_explain.log_nested_statements = on;
set auto_explain.log_level = notice;
select count(*) from public.fanza_code_fetch_targets(5);
SQL
)"
eq "$(grep -c 'Index Scan using videos_fanza_code_targets_idx' <<<"$plan")" 1 "発売日の索引をたどる"
eq "$(grep -c 'Sort' <<<"$plan")" 0 "全件を並べ替えない"
