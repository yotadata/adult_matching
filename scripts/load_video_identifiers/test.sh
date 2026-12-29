#!/usr/bin/env bash
# 使い捨ての DB でマイグレーションと投入を確かめる。共有の開発 DB と本番には接続しない
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh
NET="vi-net-$WT_ID"; DB="vi-db-$WT_ID"; TMP="$(mktemp -d)"
cleanup() { docker rm -f -v "$DB" >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; rm -rf "$TMP"; }
trap cleanup EXIT
docker network create "$NET" >/dev/null
docker run -d --name "$DB" --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test postgres:17 >/dev/null
until docker exec "$DB" pg_isready -q -h 127.0.0.1 -U postgres; do sleep 1; done
q() { docker exec -i "$DB" psql -X -q -t -A -F' ' -v ON_ERROR_STOP=1 -U postgres "$@"; }
eq() { [ "$1" = "$2" ] || { echo "失敗: $3"; echo "期待: $2"; echo "実際: $1"; exit 1; }; echo "ok: $3"; }

q <<'SQL'
create role anon; create role authenticated; create role service_role;
-- Supabase と同じく、新しい表は公開ロールに権限が付く状態にしてから、マイグレーションが外すことを確かめる
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
create table public.videos (id uuid primary key, source text not null, external_id text not null, maker_code text);
insert into public.videos values
 ('00000000-0000-0000-0000-000000000001', 'FANZA', 'ssis00022', 'ssis00022'),
 ('7f000000-0000-0000-0000-000000000002', 'FANZA_AMATEUR', 'ac001', 'ac001'),
 ('ffffffff-0000-0000-0000-000000000003', 'mgs', 'mgs_300MIUM-941', '300MIUM-941'),
 ('ffffffff-ffff-ffff-ffff-ffffffffffff', 'mgs', 'mgs_ABC-1', null),
 ('10000000-0000-0000-0000-000000000005', 'other', 'x', 'x'),
 ('20000000-0000-0000-0000-000000000006', 'FANZA', 'abc00001', 'abc00001'),
 ('30000000-0000-0000-0000-000000000007', 'mgs', 'mgs_DUMMY-1', '----');
SQL
q < supabase/migrations/20261231230000_add_video_identifiers.sql
line() { printf '{"video_id":"%s","external_id":"%s","status":"%s","url":"https://example.test/w","checked_at":"2026-12-27T00:00:00Z","page_codes":%s}\n' "$@"; }
{
  line 00000000-0000-0000-0000-000000000001 ssis00022 confirmed_cid '[{"media":"DVD","code":"SSIS022"},{"media":"Blu-ray","code":"9SSIS022"}]'
  line 20000000-0000-0000-0000-000000000006 abc00001 title_mismatch '[{"media":"DVD","code":"NG1"}]'
  line 7f000000-0000-0000-0000-000000000002 ac001 confirmed_cid '[{"media":"DVD","code":"NG3"}]'
  line 00000000-0000-0000-0000-000000000001 changed00001 confirmed_cid '[{"media":"DVD","code":"NG2"}]'
} > "$TMP/results.jsonl"
load() { env LOAD_PGURL="host=db user=postgres dbname=postgres" LOAD_NETWORK="$NET" PGPASSWORD=test PAUSE=0 RESULTS="$TMP/results.jsonl" "$@" bash scripts/load_video_identifiers/run.sh >/dev/null; }

load
eq "$(q -c 'select count(*) from video_identifiers')" 0 "APPLY なしでは書き込まない"
load APPLY=1
want='delivery fanza_api - abc00001
delivery fanza_api - ac001
delivery fanza_api - ssis00022
delivery mgs - 300MIUM-941
delivery mgs - ABC-1
delivery mgs - DUMMY-1
maker maker_official Blu-ray 9SSIS022
maker maker_official DVD SSIS022
retailer mgs - 300MIUM-941'
got() { q -c "select id_type, source, coalesce(edition,'-'), value from video_identifiers order by id_type, source, value collate \"C\""; }
eq "$(got)" "$want" "種類と出どころごとに入り、確認できていない分は入らない"
load APPLY=1
eq "$(got)" "$want" "もう一度実行しても増えない"
eq "$(q -c "select search_key from video_identifiers where id_type='retailer'")" 300MIUM941 "検索用の値"
eq "$(q -c "select has_table_privilege('anon','video_identifiers','select'), has_table_privilege('authenticated','video_identifiers','select'), has_table_privilege('service_role','video_identifiers','insert')")" "f f t" "公開ロールは読めない"
eq "$(q -c "select relrowsecurity from pg_class where relname='video_identifiers'")" t "RLS が有効"
q -c "delete from videos where external_id='ssis00022'"
eq "$(q -c "select count(*) from video_identifiers where id_type='maker'")" 0 "作品を消すと番号も消える"
