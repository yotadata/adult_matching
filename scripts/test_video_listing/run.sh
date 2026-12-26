#!/usr/bin/env bash
# 出演者詳細・タグ詳細のページ送りを架空データで確認する。本番には接続しない。
# 使い方: bash scripts/test_video_listing/run.sh（スクリーンショットは scripts/test_video_listing/.out/）
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_video_listing"
OUT="$DIR/.out"
mkdir -p "$OUT"
NET=video-listing-test-$WT_ID
MIGRATION=supabase/migrations/20261225140000_add_video_listing_order.sql
cleanup() { docker rm -f vl-db-$WT_ID vl-rest-$WT_ID vl-proxy-$WT_ID vl-app-$WT_ID >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
docker run -d --name vl-db-$WT_ID --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test postgres:15-alpine >/dev/null
until docker exec vl-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
psql_in() { docker exec -i vl-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }
migrate() { psql_in -d "$1" -1 < "$MIGRATION" >/dev/null; }

# 画面テスト用（少量）
psql_in < "$DIR/fixtures.sql" >/dev/null
migrate postgres
psql_in < "$DIR/assert.sql" >/dev/null
echo "db assert ok"

# 本番規模（SCALE=0 で省略）
if [ "${SCALE:-1}" = 1 ]; then
  psql_in -c 'create database scale'
  sed '/^create role/d;/^grant usage/d' "$DIR/fixtures.sql" | psql_in -d scale >/dev/null
  psql_in -d scale -c 'grant usage on schema public to anon'
  psql_in -d scale < "$DIR/scale.sql"
  start=$(date +%s); migrate scale; echo "migration on production-size data: $(($(date +%s) - start))s"
  psql_in -d scale -c 'vacuum analyze'
  psql_in -d scale < "$DIR/explain.sql"
fi

docker run -d --name vl-rest-$WT_ID --network "$NET" --network-alias rest \
  -e PGRST_DB_URI=postgres://postgres:test@db:5432/postgres -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=anon \
  postgrest/postgrest:v13.0.7 >/dev/null
docker run -d --name vl-proxy-$WT_ID --network "$NET" --network-alias proxy \
  -v "$DIR/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.4-alpine >/dev/null
docker build -q -t video-listing-app:$WT_ID -f "$DIR/app.Dockerfile" . >/dev/null
docker build -q -t video-listing-e2e:$WT_ID -f "$DIR/e2e.Dockerfile" . >/dev/null
docker run -d --name vl-app-$WT_ID --network "$NET" --network-alias app video-listing-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec vl-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" -v "$OUT:/out" video-listing-e2e:$WT_ID
echo "screenshots: $OUT"
