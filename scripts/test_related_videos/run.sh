#!/usr/bin/env bash
# 関連作品の DB 関数テストと、架空データでの画面テスト。本番には接続しない。
# 使い方: bash scripts/test_related_videos/run.sh（スクリーンショットは scripts/test_related_videos/.out/）
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_related_videos"
OUT="${1:-$DIR/.out}"
mkdir -p "$OUT"
NET=related-videos-test-$WT_ID
cleanup() { docker rm -f -v rv-db-$WT_ID rv-rest-$WT_ID rv-proxy-$WT_ID rv-app-$WT_ID >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; docker rmi related-videos-app:$WT_ID related-videos-e2e:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
docker run -d --name rv-db-$WT_ID --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test postgres:15-alpine >/dev/null
until docker exec rv-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
psql_db() { docker exec -i rv-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }
psql_db < "$DIR/fixtures.sql" >/dev/null
psql_db < supabase/migrations/20261225090000_add_get_related_videos.sql
psql_db < "$DIR/assert.sql"
# 配信終了の表示を確認する作品（本体の列は本番のマイグレーションが足す）
psql_db -c "alter table videos add column delisted_at timestamptz" \
  -c "select add_video(99, '配信終了の確認用', null, '{}', '{}')" \
  -c "update videos set delisted_at = now() where id = vid(99)" >/dev/null
psql_db < "$DIR/sections.sql" >/dev/null

docker run -d --name rv-rest-$WT_ID --network "$NET" --network-alias rest \
  -e PGRST_DB_URI=postgres://postgres:test@db:5432/postgres -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=anon \
  postgrest/postgrest:v13.0.7 >/dev/null
docker run -d --name rv-proxy-$WT_ID --network "$NET" --network-alias proxy \
  -v "$DIR/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.4-alpine >/dev/null
docker build -q -t related-videos-app:$WT_ID -f "$DIR/app.Dockerfile" . >/dev/null
docker build -q -t related-videos-e2e:$WT_ID -f "$DIR/e2e.Dockerfile" . >/dev/null
docker run -d --name rv-app-$WT_ID --network "$NET" --network-alias app related-videos-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec rv-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" -v "$OUT:/out" related-videos-e2e:$WT_ID
psql_db -c 'drop function public.get_related_videos(uuid, integer)' -c "revoke select on catalog_video_order from anon" \
  -c "create or replace function get_performer_tag_page(p_performer_id uuid, p_tag_id uuid, p_offset int, p_limit int) returns jsonb language sql as \$\$ select '{\"video_ids\":[]}'::jsonb from pg_sleep(10) \$\$" \
  -c "notify pgrst, 'reload schema'"
docker run --rm --network "$NET" related-videos-e2e:$WT_ID node e2e.mjs --fallback
echo "screenshots: $OUT"
