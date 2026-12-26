#!/usr/bin/env bash
# videos upsert の結合テスト。使い捨ての Postgres と PostgREST を Docker で起動し、終了時に削除する。
# ホストのポートは開けず、外部の取得元や本番 DB には接続しない(npm の取得のみ行う)。
set -euo pipefail
cd "$(dirname "$0")/../../.."

name="video-upsert-test-$$"
cleanup() {
  docker rm -f -v "$name-db" "$name-rest" >/dev/null 2>&1 || true
  docker network rm "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create "$name" >/dev/null
docker run -d --name "$name-db" --network "$name" --network-alias db \
  --tmpfs /var/lib/postgresql/data \
  -e POSTGRES_USER=dq -e POSTGRES_PASSWORD=dq_test -e POSTGRES_DB=dq_test postgres:17 >/dev/null
# 初期化中の一時サーバーは TCP を受けないので、TCP で待つ
for i in $(seq 60); do
  docker exec "$name-db" pg_isready -q -h 127.0.0.1 -U dq -d dq_test && break
  [[ $i -lt 60 ]] || { docker logs "$name-db" >&2; exit 1; }
  sleep 1
done
docker exec -i "$name-db" psql -X -q -U dq -d dq_test -v ON_ERROR_STOP=1 < scripts/data_quality/video-upsert-test/fixture.sql

docker run -d --name "$name-rest" --network "$name" --network-alias rest \
  -e PGRST_DB_URI=postgres://dq:dq_test@db:5432/dq_test -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=dq \
  postgrest/postgrest:v13.0.7 >/dev/null

docker run --rm --network "$name" --tmpfs /opt/test --tmpfs /root/.npm -e POSTGREST_URL=http://rest:3000 -v "$PWD/scripts:/workspace/scripts:ro" -w /workspace node:24-alpine \
  sh -c 'npm install --prefix /opt/test --no-audit --no-fund --silent @supabase/postgrest-js@2 && node --experimental-strip-types --test scripts/data_quality/video-upsert-test/upsert.test.mjs'
