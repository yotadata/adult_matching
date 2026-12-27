#!/usr/bin/env bash
# 女優一覧の並び順・行分け・検索と読みの取り込みを架空データで確認する。本番には接続しない。
# 使い方: bash scripts/test_performer_list/run.sh（スクリーンショットは scripts/test_performer_list/.out/）
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_performer_list"
OUT="$DIR/.out"
mkdir -p "$OUT"
NET=performer-list-test-$WT_ID
SECRET=test-secret-test-secret-test-secret-32
cleanup() { docker rm -f -v pl-db-$WT_ID pl-rest-$WT_ID pl-proxy-$WT_ID pl-api-$WT_ID pl-app-$WT_ID >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; docker rmi performer-list-app:$WT_ID performer-list-e2e:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
docker run -d --name pl-db-$WT_ID --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
for i in $(seq 90); do
  docker exec pl-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && break
  if [ "$i" = 90 ]; then docker logs pl-db-$WT_ID >&2; exit 1; fi
  sleep 1
done
psql_in() { docker exec -i pl-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }
psql_in < "$DIR/fixtures.sql" >/dev/null
for m in 20261230000000_add_performer_reading 20261231010000_order_japanese_names_first 20261231030000_order_overseas_performers_last 20261231050000_update_renamed_performer_names 20261231060000_merge_duplicate_performers; do
  psql_in -1 < "supabase/migrations/$m.sql" >/dev/null
done

docker run -d --name pl-rest-$WT_ID --network "$NET" --network-alias rest \
  -e PGRST_DB_URI=postgres://postgres:test@db:5432/postgres -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=anon \
  -e PGRST_JWT_SECRET="$SECRET" postgrest/postgrest:v13.0.7 >/dev/null
docker run -d --name pl-proxy-$WT_ID --network "$NET" --network-alias proxy \
  -v "$DIR/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.4-alpine >/dev/null
docker run -d --name pl-api-$WT_ID --network "$NET" --network-alias api -v "$DIR/mock-api.mjs:/mock.mjs:ro" node:24-alpine node /mock.mjs >/dev/null
sleep 3

# 手作業の指定は自動判定より優先する
psql_in -c "update performers set is_overseas = true where name = '石原詩織'" >/dev/null

# 読みの取り込み（2 回目は更新 0 件）
JWT=$(docker run --rm node:24-alpine node -e '
const b = (o) => Buffer.from(JSON.stringify(o)).toString("base64url");
const d = b({ alg: "HS256", typ: "JWT" }) + "." + b({ role: "service_role" });
console.log(d + "." + require("crypto").createHmac("sha256", process.argv[1]).update(d).digest("base64url"));' "$SECRET")
backfill() {
  docker run --rm --network "$NET" -v "$PWD/scripts/backfill_performer_ruby/index.mjs:/index.mjs:ro" \
    -e NEXT_PUBLIC_SUPABASE_URL=http://proxy:8000 -e SUPABASE_SERVICE_ROLE_KEY="$JWT" \
    -e FANZA_API_ID=x -e FANZA_API_AFFILIATE_ID=x -e FANZA_ACTRESS_API_URL=http://api:4000/ node:24-alpine node /index.mjs
}
backfill | grep -x 'fetched 169/169, updated 162'
backfill | grep -x 'fetched 169/169, updated 0'
# 並び順の先頭の 1 文字（0 日本人、1 海外、2 読みが無く記号で始まる）。LUNA は該当作品が半分未満
[ "$(psql_in -tAc "select string_agg(left(sort_key, 1), '' order by name collate \"C\") from listed_performers where name in ('LUNA', 'エマ・ローレン', '石原詩織', '＠ななし')")" = 0112 ]
# 改名した人だけ名前が FANZA の表記になる
[ "$(psql_in -tAc "select string_agg(name, ',' order by fanza_actress_id) from performers where fanza_actress_id in ('9100', '9101', '9102')")" = '新名テスト（旧名テスト）,先頭テスト,無効テスト' ]
# 統合: 出演は統合先に移り、後から古い行に紐づけても統合先になる
psql_in >/dev/null <<'EOSQL'
insert into performers (id, name, fanza_actress_id) values
  ('00000000-0000-4000-8000-0000000000a1', '統合元', '9201'), ('00000000-0000-4000-8000-0000000000a2', '統合先', '9202');
insert into video_performers values
  ('00000000-0000-4000-8000-0000000000b1', '00000000-0000-4000-8000-0000000000a1'),
  ('00000000-0000-4000-8000-0000000000b2', '00000000-0000-4000-8000-0000000000a1'),
  ('00000000-0000-4000-8000-0000000000b2', '00000000-0000-4000-8000-0000000000a2');
select merge_performer('00000000-0000-4000-8000-0000000000a1', '00000000-0000-4000-8000-0000000000a2');
-- 取り込みと同じく、両方の行をまとめて upsert する
insert into video_performers values
  ('00000000-0000-4000-8000-0000000000b3', '00000000-0000-4000-8000-0000000000a1'),
  ('00000000-0000-4000-8000-0000000000b3', '00000000-0000-4000-8000-0000000000a2')
  on conflict (video_id, performer_id) do update set performer_id = excluded.performer_id;
EOSQL
[ "$(psql_in -tAc "select string_agg(right(performer_id::text, 2) || ':' || n, ',' order by 1) from (select performer_id, count(*) n from video_performers where video_id::text like '%0000000000b_' group by 1) s")" = 'a2:3' ]
[ "$(psql_in -tAc "select has_function_privilege('anon','merge_performer(uuid, uuid)','execute')")" = f ]
# anon は書き込み用の関数を呼べない
[ "$(psql_in -tAc "select has_function_privilege('anon','set_performer_rubies(jsonb)','execute') or has_function_privilege('anon','refresh_listed_performers()','execute')")" = f ]

docker build -q -t performer-list-app:$WT_ID -f scripts/test_video_listing/app.Dockerfile . >/dev/null
docker build -q -t performer-list-e2e:$WT_ID -f "$DIR/e2e.Dockerfile" . >/dev/null
docker run -d --name pl-app-$WT_ID --network "$NET" --network-alias app performer-list-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec pl-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" -v "$OUT:/out" performer-list-e2e:$WT_ID
echo "screenshots: $OUT"
