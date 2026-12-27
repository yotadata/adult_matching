#!/usr/bin/env bash
# 女優ページの回遊枠の DB 関数テストと、架空データでの画面テスト。本番には接続しない。
# 使い方: bash scripts/test_performer_discovery/run.sh（スクリーンショットは scripts/test_performer_discovery/.out/）
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_performer_discovery"
OUT="${1:-$DIR/.out}"
mkdir -p "$OUT"
NET=performer-discovery-test-$WT_ID
cleanup() { docker rm -f -v pd-db-$WT_ID pd-rest-$WT_ID pd-proxy-$WT_ID pd-app-$WT_ID >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; docker rmi performer-discovery-app:$WT_ID performer-discovery-e2e:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
docker run -d --name pd-db-$WT_ID --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
for i in $(seq 90); do
  docker exec pd-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && break
  if [ "$i" = 90 ]; then docker logs pd-db-$WT_ID >&2; exit 1; fi
  sleep 1
done
psql_db() { docker exec -i pd-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }
psql_db < "$DIR/fixtures.sql" >/dev/null
psql_db < supabase/migrations/20261231020000_add_get_performer_discovery.sql
psql_db < "$DIR/assert.sql"

docker run -d --name pd-rest-$WT_ID --network "$NET" --network-alias rest \
  -e PGRST_DB_URI=postgres://postgres:test@db:5432/postgres -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=anon \
  postgrest/postgrest:v13.0.7 >/dev/null
docker run -d --name pd-proxy-$WT_ID --network "$NET" --network-alias proxy \
  -v "$DIR/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.4-alpine >/dev/null
docker build -q -t performer-discovery-app:$WT_ID -f scripts/test_related_videos/app.Dockerfile . >/dev/null
docker build -q -t performer-discovery-e2e:$WT_ID -f "$DIR/e2e.Dockerfile" . >/dev/null
docker run -d --name pd-app-$WT_ID --network "$NET" --network-alias app performer-discovery-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec pd-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" -v "$OUT:/out" performer-discovery-e2e:$WT_ID
psql_db -c 'drop function public.get_performer_discovery(uuid)' -c "notify pgrst, 'reload schema'"
docker run --rm --network "$NET" performer-discovery-e2e:$WT_ID node e2e.mjs --fallback
echo "screenshots: $OUT"
