#!/usr/bin/env bash
# 品質指標の結合テスト。使い捨ての Postgres を Docker で起動し、終了時に削除する。本番には接続しない。
set -euo pipefail
cd "$(dirname "$0")/../../.."

name="quality-test-$$"
cleanup() {
  docker rm -f -v "$name-db" >/dev/null 2>&1 || true
  docker network rm "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create "$name" >/dev/null
docker run -d --name "$name-db" --network "$name" --network-alias db --tmpfs /var/lib/postgresql/data \
  -e POSTGRES_USER=dq -e POSTGRES_PASSWORD=dq_test -e POSTGRES_DB=dq_test postgres:17 >/dev/null
for i in $(seq 60); do
  docker exec "$name-db" pg_isready -q -h 127.0.0.1 -U dq -d dq_test && break
  [[ $i -lt 60 ]] || { docker logs "$name-db" >&2; exit 1; }
  sleep 1
done
psql_db() { docker exec -i "$name-db" psql -X -q -U dq -d dq_test -v ON_ERROR_STOP=1 "$@"; }
heartbeat() { psql_db -f - < scripts/data_quality/quality/heartbeat.sql >/dev/null 2>&1; }

psql_db -c 'create role anon; create role authenticated; create role service_role'
heartbeat # 表が無い間は通る
psql_db < scripts/data_quality/ingestion_ops.sql
# 2 回適用できることも確認する
for _ in 1 2; do psql_db < supabase/migrations/20261231070000_add_quality_metrics.sql; done
psql_db < scripts/data_quality/quality/fixture.sql
! heartbeat # 計測が 1 件も無ければ失敗する

docker run --rm --network "$name" --tmpfs /opt/test --tmpfs /root/.npm -e DATABASE_URL=postgres://dq:dq_test@db:5432/dq_test \
  -v "$PWD/scripts:/workspace/scripts:ro" -w /workspace node:24-alpine \
  sh -c 'npm install --prefix /opt/test --no-audit --no-fund --silent pg@8 && node --test scripts/data_quality/quality/quality.test.mjs'
heartbeat # 計測した直後は通る
