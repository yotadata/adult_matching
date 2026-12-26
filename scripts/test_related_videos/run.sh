#!/usr/bin/env bash
# 関連作品の DB 関数テストと、架空データでの画面テスト。本番には接続しない。
# 使い方: bash scripts/test_related_videos/run.sh（スクリーンショットは scripts/test_related_videos/.out/）
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR="$PWD/scripts/test_related_videos"
OUT="${1:-$DIR/.out}"
mkdir -p "$OUT"
NET=related-videos-test
cleanup() { docker rm -f rv-db rv-rest rv-proxy rv-app >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
docker run -d --name rv-db --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test postgres:15-alpine >/dev/null
until docker exec rv-db pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
psql_db() { docker exec -i rv-db psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }
psql_db < "$DIR/fixtures.sql" >/dev/null
psql_db < supabase/migrations/20261225090000_add_get_related_videos.sql
psql_db < "$DIR/assert.sql"
# 配信終了の表示を確認する作品（本体の列は本番のマイグレーションが足す）
psql_db -c "alter table videos add column delisted_at timestamptz" \
  -c "select add_video(99, '配信終了の確認用', null, '{}', '{}')" \
  -c "update videos set delisted_at = now() where id = vid(99)" >/dev/null

docker run -d --name rv-rest --network "$NET" --network-alias rest \
  -e PGRST_DB_URI=postgres://postgres:test@db:5432/postgres -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=anon \
  postgrest/postgrest:v13.0.7 >/dev/null
docker run -d --name rv-proxy --network "$NET" --network-alias proxy \
  -v "$DIR/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.4-alpine >/dev/null
docker build -q -t related-videos-app -f "$DIR/app.Dockerfile" . >/dev/null
docker build -q -t related-videos-e2e -f "$DIR/e2e.Dockerfile" . >/dev/null
docker run -d --name rv-app --network "$NET" --network-alias app related-videos-app >/dev/null
for _ in $(seq 60); do docker exec rv-app curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" -v "$OUT:/out" related-videos-e2e
psql_db -c 'drop function public.get_related_videos(uuid, integer)' -c "notify pgrst, 'reload schema'"
docker run --rm --network "$NET" related-videos-e2e node e2e.mjs --fallback
echo "screenshots: $OUT"
